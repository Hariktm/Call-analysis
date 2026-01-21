from flask import Flask, render_template, request, redirect, url_for, session, send_file, jsonify, has_request_context, flash
import requests
import json
import ibm_boto3
from ibm_botocore.client import Config
from ibm_botocore.config import Config as BotocoreConfig
import urllib.parse
import os
from datetime import datetime
from dotenv import load_dotenv
import logging
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from botocore.exceptions import ClientError
from urllib.parse import urlparse
import re
import unicodedata
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry
from ratelimit import limits, sleep_and_retry
from threading import Thread

# Load environment variables from .env file
load_dotenv()

# Define required environment variables
REQUIRED_ENV_VARS = [
    'FLASK_SECRET_KEY',
    'COS_API_KEY',
    'COS_SERVICE_INSTANCE_ID',
    'COS_ENDPOINT',
    'COS_BUCKET',
    'ASSISTO_API_URL',
    'WATSONX_API_KEY',
    'WATSONX_URL',
    'WATSONX_PROJECT_ID',
    'WATSONX_MODEL_ID',
    'WATSONX_AUTH_URL',
    'SALESFORCE_CLIENT_ID',
    'SALESFORCE_CLIENT_SECRET',
    'SALESFORCE_USERNAME',
    'SALESFORCE_PASSWORD',
    'SALESFORCE_TOKEN_URL',
    'SALESFORCE_API_URL'
]

# Custom filter to sanitize non-ASCII characters for console
class ConsoleSafeFilter(logging.Filter):
    def filter(self, record):
        if isinstance(record.msg, str):
            record.msg = unicodedata.normalize('NFKD', record.msg).encode('ascii', 'replace').decode('ascii')
        return True

# Set up logging: console (ASCII-safe) and file (UTF-8)
console_handler = logging.StreamHandler()
console_handler.addFilter(ConsoleSafeFilter())
console_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

file_handler = logging.FileHandler('app.log', encoding='utf-8')
file_handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))

logging.basicConfig(
    level=logging.INFO,
    handlers=[console_handler, file_handler]
)
logger = logging.getLogger(__name__)

# Validate environment variables
for var in REQUIRED_ENV_VARS:
    if not os.getenv(var):
        logger.error(f"Missing required environment variable: {var}")

# Load environment variables
FLASK_SECRET_KEY = os.getenv('FLASK_SECRET_KEY')
COS_API_KEY = os.getenv('COS_API_KEY')
COS_SERVICE_INSTANCE_ID = os.getenv('COS_SERVICE_INSTANCE_ID')
COS_ENDPOINT = os.getenv('COS_ENDPOINT')
COS_BUCKET = os.getenv('COS_BUCKET')
ASSISTO_API_URL = os.getenv('ASSISTO_API_URL')
WATSONX_API_KEY = os.getenv('WATSONX_API_KEY')
WATSONX_URL = os.getenv('WATSONX_URL')
WATSONX_PROJECT_ID = os.getenv('WATSONX_PROJECT_ID')
WATSONX_MODEL_ID = os.getenv('WATSONX_MODEL_ID')
WATSONX_AUTH_URL = os.getenv('WATSONX_AUTH_URL')
SALESFORCE_CLIENT_ID = os.getenv('SALESFORCE_CLIENT_ID')
SALESFORCE_CLIENT_SECRET = os.getenv('SALESFORCE_CLIENT_SECRET')
SALESFORCE_USERNAME = os.getenv('SALESFORCE_USERNAME')
SALESFORCE_PASSWORD = os.getenv('SALESFORCE_PASSWORD')
SALESFORCE_TOKEN_URL = os.getenv('SALESFORCE_TOKEN_URL')
SALESFORCE_API_URL = os.getenv('SALESFORCE_API_URL')
PROXY_HOST = os.getenv('PROXY_HOST')

# Proxy configuration (optional)
proxies = {'http': PROXY_HOST, 'https': PROXY_HOST} if PROXY_HOST else None

# Initialize Flask app
app = Flask(__name__)
app.secret_key = FLASK_SECRET_KEY or 'fallback-secret-key-for-dev'

# Initialize COS client
def initialize_cos_client():
    try:
        session = requests.Session()
        retries = Retry(
            total=10,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["GET", "POST"]
        )
        session.mount('https://', HTTPAdapter(max_retries=retries))
        if proxies:
            session.proxies.update(proxies)
            logger.info(f"Using proxy: {PROXY_HOST}")

        cos_client = ibm_boto3.client(
            's3',
            ibm_api_key_id=COS_API_KEY,
            ibm_service_instance_id=COS_SERVICE_INSTANCE_ID,
            config=Config(
                signature_version='oauth',
                connect_timeout=30,
                read_timeout=300,
                retries={
                    'max_attempts': 10,
                    'mode': 'standard'
                }
            ),
            endpoint_url=COS_ENDPOINT
        )
        logger.info("Successfully initialized COS client")
        return cos_client
    except Exception as e:
        logger.error(f"Failed to initialize COS client: {e}")
        raise

cos_client = initialize_cos_client()

# Global variables
json_files = None
PAUSE_PROCESSING = False
STATE_FILE = 'batch_state.json'

# Rate limit configurations
ASSISTO_CALLS_PER_MINUTE = 60
WATSONX_CALLS_PER_MINUTE = 120
SALESFORCE_CALLS_PER_MINUTE = 100

@sleep_and_retry
@limits(calls=ASSISTO_CALLS_PER_MINUTE, period=60)
def rate_limited_assisto_call(*args, **kwargs):
    return process_audio_with_assisto(*args, **kwargs)

@sleep_and_retry
@limits(calls=WATSONX_CALLS_PER_MINUTE, period=60)
def rate_limited_watsonx_call(*args, **kwargs):
    return create_watsonx_session().post(*args, **kwargs)

@sleep_and_retry
@limits(calls=SALESFORCE_CALLS_PER_MINUTE, period=60)
def rate_limited_salesforce_call(*args, **kwargs):
    return requests.post(*args, **kwargs)

def save_batch_state(processed_files, failed_files, current_batch_start, total_files):
    state = {
        'processed_files': list(processed_files),
        'failed_files': failed_files,
        'current_batch_start': current_batch_start,
        'total_files': total_files,
        'timestamp': datetime.now().isoformat()
    }
    try:
        with open(STATE_FILE, 'w', encoding='utf-8') as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
        logger.info(f"Saved batch state to {STATE_FILE}")
    except Exception as e:
        logger.error(f"Failed to save batch state: {e}")

def load_batch_state():
    if not os.path.exists(STATE_FILE):
        logger.info("No batch state file found, starting fresh")
        return set(), [], 0, 0
    try:
        with open(STATE_FILE, 'r', encoding='utf-8') as f:
            state = json.load(f)
        processed_files = set(state.get('processed_files', []))
        failed_files = state.get('failed_files', [])
        current_batch_start = state.get('current_batch_start', 0)
        total_files = state.get('total_files', 0)
        logger.info(f"Loaded batch state: {len(processed_files)} processed, {len(failed_files)} failed")
        return processed_files, failed_files, current_batch_start, total_files
    except Exception as e:
        logger.error(f"Failed to load batch state: {e}")
        return set(), [], 0, 0

def get_cos_files():
    global json_files
    if json_files is None:
        start_time = time.time()
        logger.info("Fetching JSON files from IBM COS")
        json_files = []
        try:
            paginator = cos_client.get_paginator('list_objects_v2')
            for page in paginator.paginate(Bucket=COS_BUCKET):
                if 'Contents' not in page:
                    logger.warning(f"No objects found in bucket: {COS_BUCKET}")
                    break
                for obj in page.get('Contents', []):
                    key = obj['Key']
                    if key.endswith('.json'):
                        json_files.append(key)
                        logger.info(f"Found JSON file: {key}")
            logger.info(f"Found {len(json_files)} JSON files in {time.time() - start_time:.2f} seconds")
        except Exception as e:
            logger.error(f"Failed to list objects in COS: {e}")
            json_files = []
            if has_request_context():
                session['errors'] = [f"Failed to connect to IBM COS: {str(e)}. Please check network or credentials."]
        return json_files
    else:
        logger.info(f"Reusing existing JSON files: {len(json_files)}")
    return json_files

def parse_call_duration(duration_str):
    try:
        time_obj = datetime.strptime(duration_str, "%H:%M:%S")
        seconds = time_obj.hour * 3600 + time_obj.minute * 60 + time_obj.second
        logger.info(f"Parsed CallDuration '{duration_str}' to {seconds} seconds")
        return seconds
    except ValueError as e:
        logger.error(f"Failed to parse CallDuration '{duration_str}': {e}")
        return 0

def get_json_from_cos(bucket, key):
    try:
        response = cos_client.get_object(Bucket=bucket, Key=key)
        json_data = json.loads(response['Body'].read().decode('utf-8'))
        logger.info(f"Retrieved JSON data for {key}")
        return json_data
    except ClientError as e:
        logger.error(f"Failed to retrieve JSON from COS: {e}")
        return None
    except json.JSONDecodeError as e:
        logger.error(f"Invalid JSON format for key {key}: {e}")
        return None

def download_audio_file(audio_url):
    try:
        logger.info(f"Downloading audio from: {audio_url}")
        audio_response = requests.get(audio_url, stream=True, timeout=(30, 300))
        audio_response.raise_for_status()
        parsed_url = urlparse(audio_url)
        filename = os.path.basename(parsed_url.path) or f"temp_audio_{time.time()}.mp3"
        with open(filename, 'wb') as f:
            for chunk in audio_response.iter_content(chunk_size=8192):
                if chunk:
                    f.write(chunk)
        logger.info(f"Successfully downloaded audio to: {filename}")
        return filename
    except requests.RequestException as e:
        logger.error(f"Error downloading audio file from {audio_url}: {e}")
        return None

def process_audio_with_assisto(filename, apikey=None, json_data=None):
    try:
        if not filename or not os.path.exists(filename):
            logger.error(f"File not found: {filename}")
            return {"status": "error", "response": f"File not found: {filename}"}
        
        if not ASSISTO_API_URL:
            logger.error("ASSISTO_API_URL is not defined")
            return {"status": "error", "response": "ASSISTO_API_URL is not defined"}
        
        with open(filename, 'rb') as f:
            files = [('file', (filename, f, 'audio/mpeg'))]
            headers = {}
            if apikey:
                headers['Authorization'] = f"Bearer {apikey}"
            
            payload = {
                "transcribe": "true",
                "monitorUCID": json_data.get("monitorUCID", ""),
                "AgentID": json_data.get("AgentID", "")
            }
            
            logger.info(f"Sending request to Assisto API at {ASSISTO_API_URL} with payload: {payload}")
            session = create_watsonx_session()
            response = session.post(ASSISTO_API_URL, headers=headers, data=payload, files=files, timeout=(30, 300))
            response.raise_for_status()
            
            if response.status_code == 200:
                raw_response = response.text
                logger.info(f"Raw Assisto API response length: {len(raw_response)}")
                
                try:
                    response_data = response.json()
                    if isinstance(response_data, dict) and 'result' in response_data and response_data['result']:
                        speaker_texts = {}
                        for item in response_data['result']:
                            speaker = item.get('speaker', '0')
                            message = item.get('message', '').strip()
                            if message:
                                if speaker in speaker_texts:
                                    speaker_texts[speaker] += ' ' + message
                                else:
                                    speaker_texts[speaker] = message
                        combined_transcript = ' '.join(speaker_texts.values()) or json.dumps(response_data)
                        logger.info(f"Combined transcript from Assisto length: {len(combined_transcript)}")
                        return {"status": "success", "transcription": combined_transcript, "response": response_data}
                    else:
                        logger.warning(f"Unexpected response format from Assisto: {response_data}")
                        return {"status": "success", "transcription": raw_response, "response": response_data}
                except ValueError:
                    if blind_text_response(response.text.strip()):
                        logger.warning(f"Non-JSON response from Assisto: {response.text[:200]}...")
                        return {"status": "success", "transcription": response.text, "response": response.text}
                    return {"status": "success", "transcription": None, "response": response.text}
            else:
                logger.error(f"Assisto API failed with status {response.status_code}: {response.text}")
                return {"status": "error", "response": f"API request failed with status code {response.status_code}"}
    except requests.RequestException as e:
        logger.error(f"Error during Assisto API request: {e}")
        return {"status": "error", "response": f"Error during API request: {e}"}
    except FileNotFoundError:
        logger.error(f"File not found: {filename}")
        return {"status": "error", "response": f"File not found: {filename}"}
    except Exception as e:
        logger.error(f"Unexpected error in process_audio_with_assisto: {e}", exc_info=True)
        return {"status": "error", "response": f"Unexpected error: {str(e)}"}

def blind_text_response(text):
    return len(text) > 50

def process_audio_from_cos(file_key):
    errors = []
    if has_request_context():
        session.clear()
        logger.info("Cleared session for web interface processing")
    else:
        logger.info("Skipping session clear in batch processing mode")
    try:
        logger.info(f"Processing file from COS: {file_key}")
        json_data = get_json_from_cos(COS_BUCKET, file_key)
        if not json_data:
            errors.append("Failed to retrieve or parse JSON data.")
            return errors, None, None, None, None, None
        
        audio_url = json_data.get('AudioFile', '').strip()
        monitor_ucid = json_data.get('monitorUCID', 'Unknown')
        
        if not audio_url or not urllib.parse.urlparse(audio_url).scheme:
            logger.info(f"File {file_key} has no valid AudioFile URL, generating simplified output")
            transcript = "No audio URL is available"
            json_str = create_json_output(file_key, transcript, ["Not processed due to missing URL", "Unknown"], "Not processed due to missing URL", transcript, None)
            return errors, transcript, ["Not processed due to missing URL", "Unknown"], "Not processed due to missing URL", transcript, None
        
        duration_str = json_data.get('CallDuration', '00:00:00')
        duration_seconds = parse_call_duration(duration_str)
        
        if duration_seconds <= 15:
            logger.info(f"File {file_key} has duration <= 15 seconds ({duration_seconds}s), generating simplified output")
            transcript = "Call is less than 15 sec"
            json_str = create_json_output(file_key, transcript, ["Not processed due to short duration", "Unknown"], "Not processed due to short duration", transcript, None)
            return errors, transcript, ["Not processed due to short duration", "Unknown"], "Not processed due to short duration", transcript, None
        
        logger.info(f"Downloading audio from {audio_url}")
        filename = download_audio_file(audio_url)
        if not filename:
            errors.append("Failed to download audio file.")
            return errors, None, None, None, None, None
        
        logger.info(f"Processing audio file {filename} with Assisto API")
        assisto_result = process_audio_with_assisto(filename, json_data.get('Apikey'), json_data)
        if assisto_result["status"] == "error":
            errors.append(f"Assisto API error: {assisto_result['response']}")
            return errors, None, None, None, None, None
        transcript = assisto_result.get("transcription", "No transcription available.")
        logger.info(f"Assisto transcription length: {len(transcript)}")
        
        try:
            os.remove(filename)
            logger.info(f"Temporary file {filename} deleted.")
        except OSError as e:
            logger.error(f"Failed to delete temporary file: {e}")
        
        def run_separatespeakers(trans):
            return Separatespeakers(trans)

        def run_getinsights(trans):
            return Getinsights(trans)

        def run_getcallquality(trans):
            return Getcallquality(trans)

        def run_getcustomerdetails(trans):
            return GetCustomerDetails(trans)

        with ThreadPoolExecutor(max_workers=4) as executor:
            future_separated = executor.submit(run_separatespeakers, transcript)
            future_insights = executor.submit(run_getinsights, transcript)
            future_callquality = executor.submit(run_getcallquality, transcript)
            future_customerdetails = executor.submit(run_getcustomerdetails, transcript)

            separated_transcript = future_separated.result()
            insights = future_insights.result()
            callquality = future_callquality.result()
            customer_details = future_customerdetails.result()

        logger.info(f"Separated transcript length: {len(separated_transcript)}")
        logger.info(f"Insights: {insights}")
        logger.info(f"Call quality: {callquality}")
        logger.info(f"Customer details: {customer_details}")
        
        create_json_output(file_key, transcript, insights, callquality, separated_transcript, customer_details)
        return errors, separated_transcript, insights, callquality, transcript, customer_details
    
    except Exception as e:
        logger.error(f"Unexpected error in process_audio_from_cos: {e}")
        errors.append(f"Error processing {file_key}: {e}")
        return errors, None, None, None, None, None

def create_json_output(file_key, transcript, insights, callquality, separated, customer_details):
    logger.info(f"Processing insights: {insights!r}")
    try:
        insight_summary, sentiment = insights
    except ValueError as e:
        logger.error(f"Error unpacking insights: {e}. Insights: {insights!r}")
        insight_summary = "Error: Could not extract summary"
        sentiment = "Error: Could not extract sentiment"

    json_data = get_json_from_cos(COS_BUCKET, file_key)
    monitor_ucid = json_data.get('monitorUCID', 'Unknown') if json_data else 'Unknown'

    output_data = {
        "monitorUCID": monitor_ucid,
        "call_transcription": {
            "raw_transcript": transcript,
            "separated_transcript": separated if transcript not in ["No audio URL is available", "Call is less than 15 sec"] else transcript
        }
    }
    if transcript not in ["No audio URL is available", "Call is less than 15 sec"]:
        output_data.update({
            "call_insight": {
                "summary": insight_summary
            },
            "call_rating": {
                "quality": callquality
            },
            "call_sentiment_analysis": {
                "sentiment": sentiment
            },
            "caller_tone_emotion": customer_details.get("caller_tone", "Unknown") if customer_details else "Unknown",
            "customer_tone_emotion": customer_details.get("customer_tone", "Unknown") if customer_details else "Unknown",
            "customer_intent": customer_details.get("intent", "Unknown") if customer_details else "Unknown",
            "customer_urgency": customer_details.get("urgency", "Unknown") if customer_details else "Unknown"
        })

    try:
        json_str = json.dumps(output_data, indent=2, ensure_ascii=False)
        filename = f"output_{file_key.replace('.json', '')}_{datetime.now().strftime('%Y%m%d%H%M%S')}.json"
        os.makedirs('temp', exist_ok=True)
        temp_path = os.path.join('temp', filename)
        with open(temp_path, 'w', encoding='utf-8') as f:
            f.write(json_str)
        if has_request_context():
            session['json_filename'] = filename
            session['json_path'] = temp_path
            session['customer_details'] = customer_details or {}
            logger.info(f"Stored JSON output in session: {temp_path}")
        else:
            logger.info(f"Created JSON output without session (batch mode): {temp_path}")
        return json_str
    except Exception as e:
        logger.error(f"Failed to create JSON output: {e}")
        return json.dumps({"error": "Failed to create JSON output"})

@app.route('/', methods=['GET', 'POST'])
def index():
    session.setdefault('transcript_ref', None)
    session.setdefault('insights_ref', None)
    session.setdefault('callquality_ref', None)
    session.setdefault('json_filename', None)
    session.setdefault('json_path', None)
    session.setdefault('errors', [])
    session.setdefault('customer_details', {})

    try:
        json_files = get_cos_files()
    except Exception as e:
        logger.error(f"Error fetching COS files: {e}")
        json_files = []
        session['errors'].append(f"Failed to fetch COS files: {str(e)}")

    errors = session.get('errors', [])
    if request.method == 'POST':
        selected_file = request.form.get('selected_file')
        if selected_file and selected_file in json_files:
            logger.info(f"Processing selected file: {selected_file}")
            errors, separated, insights, callquality, transcript, customer_details = process_audio_from_cos(selected_file)
            if not errors:
                os.makedirs('temp', exist_ok=True)
                transcript_path = os.path.join('temp', f"transcript_{selected_file}.txt")
                insights_path = os.path.join('temp', f"insights_{selected_file}.txt")
                callquality_path = os.path.join('temp', f"callquality_{selected_file}.txt")
                
                with open(transcript_path, 'w', encoding='utf-8') as f:
                    f.write(separated)
                with open(insights_path, 'w', encoding='utf-8') as f:
                    if isinstance(insights, list) and len(insights) == 2 and transcript not in ["No audio URL is available", "Call is less than 15 sec"]:
                        f.write(f"Insights Summary: {insights[0]}\nSentiment: {insights[1]}\n")
                        f.write(f"Caller Tone/Emotion: {customer_details.get('caller_tone', 'Unknown')}\n")
                        f.write(f"Customer Tone/Emotion: {customer_details.get('customer_tone', 'Unknown')}\n")
                        f.write(f"Customer Intent: {customer_details.get('intent', 'Unknown')}\n")
                        f.write(f"Customer Urgency: {customer_details.get('urgency', 'Unknown')}\n")
                    else:
                        f.write("Not processed due to missing URL or short duration.")
                with open(callquality_path, 'w', encoding='utf-8') as f:
                    f.write(callquality or "Not processed due to missing URL or short duration.")
                
                session['transcript_ref'] = transcript_path
                session['insights_ref'] = insights_path
                session['callquality_ref'] = callquality_path
                session['last_processed'] = selected_file
                session['customer_details'] = customer_details or {}
                session['errors'] = []
                logger.info(f"Stored data in temporary files: {transcript_path}, {insights_path}, {callquality_path}")
            else:
                session['transcript_ref'] = None
                session['insights_ref'] = None
                session['callquality_ref'] = None
                session['separated'] = f"Error: {' '.join(errors) if errors else 'No valid transcription available.'}"
                session['customer_details'] = {}
                session['errors'] = errors
                logger.error(f"Errors or no valid transcript: {errors or 'None'}")
            return redirect(url_for('index'))
        else:
            errors.append("Invalid file selection or file not found.")
            session['errors'] = errors

    call_transcript = "Select a JSON file to get call transcript"
    call_insights = "Select a JSON file to get insights"
    call_quality = "Select a JSON file to get call quality"
    
    if session.get('transcript_ref') and os.path.exists(session['transcript_ref']):
        with open(session['transcript_ref'], 'r', encoding='utf-8') as f:
            call_transcript = f.read()
    if session.get('insights_ref') and os.path.exists(session['insights_ref']):
        with open(session.get('insights_ref'), 'r', encoding='utf-8') as f:
            call_insights = f.read()
    if session.get('callquality_ref') and os.path.exists(session['callquality_ref']):
        with open(session.get('callquality_ref'), 'r', encoding='utf-8') as f:
            call_quality = f.read()

    if 'last_processed' in session and session['last_processed'] in json_files:
        selected_file = session['last_processed']
    else:
        selected_file = None

    customer_details = session.get('customer_details', {})
    caller_tone = customer_details.get('caller_tone', 'Unknown')
    customer_tone = customer_details.get('customer_tone', 'Unknown')
    customer_intent = customer_details.get('intent', 'Unknown')
    customer_urgency = customer_details.get('urgency', 'Unknown')

    return render_template('index.html', 
                         json_files=json_files, 
                         call_transcript=call_transcript,
                         call_insights=call_insights,
                         call_quality=call_quality,
                         failed_files=[],
                         errors=errors,
                         json_filename=session['json_filename'],
                         selected_file=selected_file,
                         caller_tone=caller_tone,
                         customer_tone=customer_tone,
                         customer_intent=customer_intent,
                         customer_urgency=customer_urgency)

@app.route('/api/process', methods=['POST'])
def api_process():
    try:
        data = request.get_json()
        if not data or 'file_key' not in data:
            return jsonify({"error": "Missing file_key in request"}), 400
        file_key = data['file_key']
        json_files = get_cos_files()
        if file_key not in json_files:
            return jsonify({"error": f"Invalid file_key: {file_key} not found in {len(json_files)} files"}), 400
        logger.info(f"Processing API request for file: {file_key}")
        json_data = get_json_from_cos(COS_BUCKET, file_key)
        if not json_data:
            return jsonify({"error": "Failed to retrieve or parse JSON data."}), 400
        
        audio_url = json_data.get('AudioFile', '').strip()
        monitor_ucid = json_data.get('monitorUCID', 'Unknown')
        
        if not audio_url or not urllib.parse.urlparse(audio_url).scheme:
            logger.info(f"File {file_key} has no valid AudioFile URL, returning simplified output")
            response = {
                "monitorUCID": monitor_ucid,
                "call_transcription": {
                    "raw_transcript": "No audio URL is available",
                    "separated_transcript": "No audio URL is available"
                }
            }
            return jsonify(response), 200
        
        duration_str = json_data.get('CallDuration', '00:00:00')
        duration_seconds = parse_call_duration(duration_str)
        
        if duration_seconds <= 15:
            logger.info(f"File {file_key} has duration <= 15 seconds ({duration_seconds}s), returning simplified output")
            response = {
                "monitorUCID": monitor_ucid,
                "call_transcription": {
                    "raw_transcript": "Call is less than 15 sec",
                    "separated_transcript": "Call is less than 15 sec"
                }
            }
            return jsonify(response), 200
        
        errors, separated, insights, callquality, transcript, customer_details = process_audio_from_cos(file_key)
        if errors:
            return jsonify({"error": errors[0], "status": "failed"}), 400
        
        insight_summary, sentiment = insights
        response = {
            "monitorUCID": monitor_ucid,
            "call_transcription": {
                "raw_transcript": transcript,
                "separated_transcript": separated
            },
            "call_insight": {
                "summary": insight_summary
            },
            "call_rating": {
                "quality": callquality
            },
            "call_sentiment_analysis": {
                "sentiment": sentiment
            },
            "caller_tone_emotion": customer_details.get("caller_tone", "Unknown") if customer_details else "Unknown",
            "customer_tone_emotion": customer_details.get("customer_tone", "Unknown") if customer_details else "Unknown",
            "customer_intent": customer_details.get("intent", "Unknown") if customer_details else "Unknown",
            "customer_urgency": customer_details.get("urgency", "Unknown") if customer_details else "Unknown"
        }
        logger.info(f"API response: {response}")
        return jsonify(response), 200
    except Exception as e:
        logger.error(f"Exception in api_process: {str(e)}", exc_info=True)
        return jsonify({"error": "Internal server error", "details": str(e)}), 500

def process_single_json(file_key):
    logger.info(f"Processing JSON file: {file_key}")
    try:
        errors, separated, insights, callquality, transcript, customer_details = process_audio_from_cos(file_key)
        
        if errors or (not transcript and transcript not in ["No audio URL is available", "Call is less than 15 sec"]):
            logger.error(f"Failed to process {file_key}: {errors or 'No valid transcript'}")
            return file_key, False, errors or ["No valid transcript"]
        
        json_str = create_json_output(file_key, transcript, insights, callquality, separated, customer_details)
        output_data = json.loads(json_str)
        
        success = push_to_salesforce(output_data, file_key)
        if success:
            logger.info(f"Successfully processed and pushed {file_key} to Salesforce")
            return file_key, True, []
        else:
            logger.error(f"Failed to push {file_key} to Salesforce")
            return file_key, False, ["Failed to push to Salesforce"]
    except Exception as e:
        logger.error(f"Error processing {file_key}: {e}")
        return file_key, False, [str(e)]

def process_and_push_all_jsons(max_workers=10, batch_size=100):
    global PAUSE_PROCESSING
    try:
        logger.info("Starting batch processing of JSON files")
        start_time = time.time()
        json_files = get_cos_files()
        if not json_files:
            logger.warning("No JSON files found to process")
            return
        
        processed_files, failed_files, current_batch_start, total_files = load_batch_state()
        total_files = len(json_files)
        
        if not processed_files:
            processed_files = set()
            failed_files = []
            current_batch_start = 0

        total_processed = len(processed_files)
        total_pushed = sum(1 for _, success, _ in [(f, True, []) for f in processed_files] if success)

        for batch_start in range(current_batch_start, total_files, batch_size):
            if PAUSE_PROCESSING:
                logger.info(f"Pausing batch processing at batch start {batch_start}")
                save_batch_state(processed_files, failed_files, batch_start, total_files)
                PAUSE_PROCESSING = False
                return

            batch_files = [f for f in json_files[batch_start:batch_start + batch_size] if f not in processed_files]
            if not batch_files:
                logger.info(f"Batch {batch_start // batch_size + 1} is empty (all files processed)")
                continue

            logger.info(f"Processing batch {batch_start // batch_size + 1} with {len(batch_files)} files")

            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_file = {executor.submit(process_single_json, file_key): file_key 
                                 for file_key in batch_files}
                
                for future in as_completed(future_to_file):
                    file_key = future_to_file[future]
                    try:
                        file_key, success, errors = future.result()
                        total_processed += 1
                        processed_files.add(file_key)
                        if success:
                            total_pushed += 1
                        else:
                            failed_files.append((file_key, errors))
                    except Exception as e:
                        logger.error(f"Unexpected error for {file_key}: {e}")
                        failed_files.append((file_key, [str(e)]))
                        processed_files.add(file_key)
                    
                    if total_processed % 100 == 0:
                        logger.info(f"Progress: {total_processed}/{total_files} files processed, "
                                   f"{total_pushed} pushed successfully")
                        save_batch_state(processed_files, failed_files, batch_start, total_files)

            time.sleep(1)

        save_batch_state(processed_files, failed_files, total_files, total_files)
        logger.info(f"Completed batch processing in {time.time() - start_time:.2f} seconds")
        logger.info(f"Summary: Total JSON files processed: {total_processed}, "
                   f"Total call transcriptions pushed to Salesforce: {total_pushed}, "
                   f"Failed files: {len(failed_files)}")
        if failed_files:
            logger.warning(f"Failed files: {[f[0] for f in failed_files]}")
            for file_key, errors in failed_files:
                logger.warning(f"Errors for {file_key}: {errors}")

    except Exception as e:
        logger.error(f"Unexpected error in batch processing: {e}")
        save_batch_state(processed_files, failed_files, current_batch_start, total_files)

def get_salesforce_access_token():
    payload = {
        "grant_type": "password",
        "client_id": SALESFORCE_CLIENT_ID,
        "client_secret": SALESFORCE_CLIENT_SECRET,
        "username": SALESFORCE_USERNAME,
        "password": SALESFORCE_PASSWORD
    }
    
    try:
        response = requests.post(SALESFORCE_TOKEN_URL, data=payload, timeout=(30, 60))
        response.raise_for_status()
        access_token = response.json().get("access_token")
        logger.info("Successfully obtained Salesforce access token")
        return access_token
    except requests.RequestException as e:
        logger.error(f"Failed to get Salesforce access token: {e}")
        raise

def push_to_salesforce(data, file_key):
    try:
        access_token = get_salesforce_access_token()
        headers = {
            "Authorization": f"Bearer {access_token}",
            "Content-Type": "application/json"
        }
        
        response = requests.post(SALESFORCE_API_URL, headers=headers, json=data, timeout=(30, 300))
        if response.status_code == 200:
            logger.info(f"Successfully pushed data to Salesforce for file {file_key}: {response.text}")
            return True
        else:
            logger.error(f"Failed to push data to Salesforce for file {file_key}: {response.status_code} - {response.text}")
            return False
    except requests.RequestException as e:
        logger.error(f"Error pushing data to Salesforce for file {file_key}: {e}")
        return False

def access_token():
    headers = {"Content-Type": "application/x-www-form-urlencoded", "Accept": "application/json"}
    data = {"grant_type": "urn:ibm:params:oauth:grant-type:apikey", "apikey": WATSONX_API_KEY}
    try:
        session = requests.Session()
        retries = Retry(
            total=10,
            backoff_factor=5,
            status_forcelist=[429, 500, 502, 503, 504]
        )
        session.mount('https://', HTTPAdapter(max_retries=retries))
        response = session.post(WATSONX_AUTH_URL, headers=headers, data=data, timeout=(30, 300))
        response.raise_for_status()
        return response.json()['access_token']
    except requests.RequestException as e:
        logger.error(f"Failed to get Watsonx access token: {e}")
        raise

def chunk_transcript(transcript, max_chunk_length=800):
    try:
        sentences = re.split(r'(?<=[.!?])\s+', transcript.strip())
        chunks = []
        current_chunk = []
        current_length = 0

        for sentence in sentences:
            sentence_length = len(sentence)
            if current_length + sentence_length > max_chunk_length:
                if current_chunk:
                    chunks.append(' '.join(current_chunk))
                    current_chunk = [sentence]
                    current_length = sentence_length
                else:
                    while sentence:
                        chunks.append(sentence[:max_chunk_length])
                        sentence = sentence[max_chunk_length:]
                        current_length = 0
            else:
                current_chunk.append(sentence)
                current_length += sentence_length

        if current_chunk:
            chunks.append(' '.join(current_chunk))

        if not chunks:
            chunks = [transcript[i:i+max_chunk_length] for i in range(0, len(transcript), max_chunk_length)]

        logger.info(f"Split transcript into {len(chunks)} chunks: {[len(c) for c in chunks]}")
        return chunks
    except Exception as e:
        logger.error(f"Failed to chunk transcript: {e}")
        return [transcript[i:i+max_chunk_length] for i in range(0, len(transcript), max_chunk_length)]

def create_watsonx_session():
    session = requests.Session()
    retries = Retry(
        total=10,
        backoff_factor=5,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["POST"]
    )
    session.mount('https://', HTTPAdapter(max_retries=retries))
    return session

def process_chunk_separatespeakers(chunk, chunk_index, total_chunks):
    start_time = time.time()
    prompt_template = """
    Convert the following transcript into a conversation format with turns labeled as "Speaker1:" or "Speaker2:". The transcript may contain English and Hindi text. Alternate speakers naturally, ensuring each turn is on a new line.
    Transcript:
    {chunk}
    Output format:
    Speaker1: [Text]
    Speaker2: [Text]
    """
    prompt = prompt_template.format(chunk=chunk)
    body = {
        "input": prompt,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 1000,
            "min_new_tokens": 30,
            "repetition_penalty": 1.05,
            "temperature": 0.1
        },
        "model_id": WATSONX_MODEL_ID,
        "project_id": WATSONX_PROJECT_ID
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token()}"
    }
    try:
        logger.info(f"Thread started for Separatespeakers chunk {chunk_index+1}/{total_chunks} with input length: {len(chunk)}")
        with create_watsonx_session() as session:
            response = session.post(WATSONX_URL, headers=headers, json=body, timeout=(30, 300))
            response.raise_for_status()
            response_text = response.json()['results'][0]['generated_text']
        logger.info(f"Thread completed for Separatespeakers chunk {chunk_index+1}/{total_chunks} in {time.time() - start_time:.2f}s")
        with open('app.log', 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now()} - Separatespeakers chunk {chunk_index+1} response: {response_text}\n")

        lines = response_text.split('\n')
        clean_lines = []
        for line in lines:
            line = line.strip()
            if not line or "transcript" in line.lower() or "conversation" in line.lower():
                continue
            if line.startswith(('Speaker1:', 'Speaker2:', 'Speaker 1:', 'Speaker 2:', '**Speaker1**:', '**Speaker2**:', '**Speaker 1**:', '**Speaker 2**:')):
                line = line.replace('Speaker 1:', 'Speaker1:').replace('Speaker 2:', 'Speaker2:')
                line = line.replace('**Speaker1**:', 'Speaker1:').replace('**Speaker2**:', 'Speaker2:')
                line = line.replace('**Speaker 1**:', 'Speaker1:').replace('**Speaker 2**:', 'Speaker2:')
                clean_lines.append(line)
        result = '\n'.join(clean_lines) if clean_lines else chunk
        return chunk_index, result
    except requests.RequestException as e:
        logger.error(f"Failed to separate speakers for chunk {chunk_index+1}: {e}")
        sentences = chunk.split('.')
        alternate_lines = []
        is_speaker1 = True
        for sentence in sentences:
            sentence = sentence.strip()
            if sentence:
                speaker = "Speaker1" if is_speaker1 else "Speaker2"
                alternate_lines.append(f"{speaker}: {sentence}.")
                is_speaker1 = not is_speaker1
        result = '\n'.join(alternate_lines)
        return chunk_index, result

def Separatespeakers(trans):
    try:
        chunks = chunk_transcript(trans, max_chunk_length=800)
        separated_chunks = [''] * len(chunks)

        with ThreadPoolExecutor(max_workers=2) as executor:
            futures = [
                executor.submit(process_chunk_separatespeakers, chunk, i, len(chunks))
                for i, chunk in enumerate(chunks)
            ]
            for future in futures:
                chunk_index, result = future.result()
                separated_chunks[chunk_index] = result
                time.sleep(1)

        combined_transcript = '\n'.join(separated_chunks)
        if combined_transcript.strip():
            logger.info(f"Combined separated transcript length: {len(combined_transcript)}")
            return combined_transcript
        else:
            logger.warning("No valid separated transcript produced, returning original")
            return trans
    except Exception as e:
        logger.error(f"Unexpected error in Separatespeakers: {e}")
        return trans

def process_chunk_getcallquality(chunk, chunk_index, total_chunks):
    start_time = time.time()
    low_info_patterns = [
        r'^(Speaker[12]: (ठीक है|धन्यवाद|अलविदा|sir|hello|hi|bye)\.? ?)+$',
        r'^\s*$'
    ]
    if any(re.match(pattern, chunk.strip(), re.IGNORECASE) for pattern in low_info_patterns):
        logger.info(f"Skipping low-information chunk {chunk_index+1}/{total_chunks}: {chunk[:50]}...")
        return chunk_index, None

    body = {
        "input": f"""
        Analyze the call quality of the following conversation transcript, which may contain English and Hindi text. Focus on meaningful interactions such as customer requests, agent responses, and issue resolution. Ignore repetitive greetings or farewells (e.g., "hello", "thank you", "goodbye", "ठीक है", "धन्यवाद", "अलविदा"). Provide a concise summary of the customer's request and the agent's action, a call rating, and the reason for the rating.
        Output format:
        Add-on Request by Customer: [Customer request]
        Action Taken for the request: [Agent action]
        Call Rating: [X out of 10]
        Reason: [Reason for rating]
        Transcript:
        {chunk or 'No transcription available'}
        """,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 500,
            "min_new_tokens": 50,
            "stop_sequences": ["/"],
            "repetition_penalty": 1.1,
            "temperature": 0.3
        },
        "model_id": WATSONX_MODEL_ID,
        "project_id": WATSONX_PROJECT_ID
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token()}"
    }
    try:
        logger.info(f"Thread started for Getcallquality chunk {chunk_index+1}/{total_chunks} with input length: {len(chunk)}")
        with create_watsonx_session() as session:
            response = session.post(WATSONX_URL, headers=headers, json=body, timeout=(30, 300))
            response.raise_for_status()
            result = response.json()['results'][0]['generated_text']
        logger.info(f"Thread completed for Getcallquality chunk {chunk_index+1}/{total_chunks} in {time.time() - start_time:.2f}s")
        with open('app.log', 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now()} - Getcallquality chunk {chunk_index+1} response: {result}\n")

        request = "No request identified"
        action = "No action identified"
        rating = "Unknown"
        reason = "No reason provided"
        lines = result.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith("Add-on Request by Customer:"):
                request = line[len("Add-on Request by Customer:"):].strip()
            elif line.startswith("Action Taken for the request:"):
                action = line[len("Action Taken for the request:"):].strip()
            elif line.startswith("Call Rating:"):
                rating = line[len("Call Rating:"):].strip()
            elif line.startswith("Reason:"):
                reason = line[len("Reason:"):].strip()

        return chunk_index, {
            "request": request,
            "action": action,
            "rating": rating,
            "reason": reason
        }
    except requests.RequestException as e:
        logger.error(f"Failed to get call quality for chunk {chunk_index+1}: {e}")
        return chunk_index, None

def Getcallquality(trans):
    chunks = chunk_transcript(trans, max_chunk_length=800)
    quality_results = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(process_chunk_getcallquality, chunk, i, len(chunks))
            for i, chunk in enumerate(chunks)
            ]
        for future in futures:
            chunk_index, result = future.result()
            quality_results[chunk_index] = result
            time.sleep(1)

    valid_results = [r for r in quality_results if r is not None]
    if not valid_results:
        return "Error: No meaningful call quality results"

    requests = []
    actions = []
    reasons = []
    ratings = []
    for result in valid_results:
        if result["request"] != "No request identified":
            requests.append(result["request"])
        if result["action"] != "No action identified":
            actions.append(result["action"])
        if result["reason"] != "No reason provided":
            reasons.append(result["reason"])
        if result["rating"] != "Unknown" and "out of" in result["rating"]:
            try:
                rating_value = float(result["rating"].split(" out of ")[0])
                ratings.append(rating_value)
            except (ValueError, IndexError):
                pass

    combined_request = " ".join(requests) or "No specific customer request identified"
    combined_action = " ".join(actions) or "No specific action taken by agent"
    combined_reason = " ".join(reasons) or "No specific reason provided"
    combined_rating = f"{round(sum(ratings) / len(ratings), 1) if ratings else 'Unknown'} out of 10"

    return f"""Add-on Request by Customer: {combined_request}
Action Taken for the request: {combined_action}
Call Rating: {combined_rating}
Reason: {combined_reason}"""

def process_chunk_getinsights(chunk, chunk_index, total_chunks):
    start_time = time.time()
    body = {
        "input": f"""
        Provide an insight summary and sentiment for the following conversation transcript, which may contain English and Hindi text.
        The sentiment must be exactly one word: "Positive", "Negative", or "Neutral".
        Output format:
        Insights Summary: insight summary...
        Sentiment: [Positive|Negative|Neutral]
        Transcript:
        {chunk or 'No transcription available'}
        """,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 1000,
            "min_new_tokens": 30,
            "stop_sequences": ["/"],
            "repetition_penalty": 1.05,
            "temperature": 0.5
        },
        "model_id": WATSONX_MODEL_ID,
        "project_id": WATSONX_PROJECT_ID
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token()}"
    }
    try:
        logger.info(f"Thread started for Getinsights chunk {chunk_index+1}/{total_chunks} with input length: {len(chunk)}")
        with create_watsonx_session() as session:
            response = session.post(WATSONX_URL, headers=headers, json=body, timeout=(30, 300))
            response.raise_for_status()
            generated_text = response.json()['results'][0]['generated_text']
        logger.info(f"Thread completed for Getinsights chunk {chunk_index+1}/{total_chunks} in {time.time() - start_time:.2f}s")
        with open('app.log', 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now()} - Getinsights chunk {chunk_index+1} response: {generated_text}\n")

        insight_summary = "No summary available"
        sentiment = "Unknown"
        lines = generated_text.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith("Insights Summary:"):
                insight_summary = line[len("Insights Summary:"):].strip()
            elif line.startswith("Sentiment:"):
                sentiment_text = line[len("Sentiment:"):].strip()
                first_word = sentiment_text.split()[0] if sentiment_text else "Unknown"
                sentiment = first_word if first_word in ["Positive", "Negative", "Neutral"] else "Unknown"
        
        return chunk_index, (insight_summary, sentiment)
    except requests.RequestException as e:
        logger.error(f"Failed to get insights for chunk {chunk_index+1}: {e}")
        if len(chunk) > 400:
            logger.info(f"Retrying chunk {chunk_index+1} with smaller size")
            smaller_chunks = chunk_transcript(chunk, max_chunk_length=400)
            for i, small_chunk in enumerate(smaller_chunks):
                try:
                    logger.info(f"Retrying sub-chunk {chunk_index+1}.{i+1} with length {len(small_chunk)}")
                    body["input"] = f"""
                    Provide an insight summary and sentiment for the following conversation transcript, which may contain English and Hindi text.
                    The sentiment must be exactly one word: "Positive", "Negative", or "Neutral".
                    Output format:
                    Insights Summary: insight summary...
                    Sentiment: [Positive|Negative|Neutral]
                    Transcript:
                    {small_chunk or 'No transcription available'}
                    """
                    with create_watsonx_session() as session:
                        response = session.post(WATSONX_URL, headers=headers, json=body, timeout=(30, 300))
                        response.raise_for_status()
                        generated_text = response.json()['results'][0]['generated_text']
                    logger.info(f"Thread completed for Getinsights sub-chunk {chunk_index+1}.{i+1} in {time.time() - start_time:.2f}s")
                    with open('app.log', 'a', encoding='utf-8') as f:
                        f.write(f"{datetime.now()} - Getinsights sub-chunk {chunk_index+1}.{i+1} response: {generated_text}\n")
                    insight_summary = "Partial summary from retry"
                    sentiment = "Unknown"
                    for line in generated_text.split('\n'):
                        line = line.strip()
                        if line.startswith("Insights Summary:"):
                            insight_summary = line[len("Insights Summary:"):].strip()
                        elif line.startswith("Sentiment:"):
                            sentiment_text = line[len("Sentiment:"):].strip()
                            first_word = sentiment_text.split()[0] if sentiment_text else "Unknown"
                            sentiment = first_word if first_word in ["Positive", "Negative", "Neutral"] else "Unknown"
                    return chunk_index, (insight_summary, sentiment)
                except requests.RequestException as e2:
                    logger.error(f"Failed retry for sub-chunk {chunk_index+1}.{i+1}: {e2}")
                    continue
        return chunk_index, ("Error: Unable to retrieve insights", "Unknown")

def Getinsights(trans):
    chunks = chunk_transcript(trans, max_chunk_length=800)
    results = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(process_chunk_getinsights, chunk, i, len(chunks))
            for i, chunk in enumerate(chunks)
        ]
        for future in futures:
            chunk_index, result = future.result()
            results[chunk_index] = result
            time.sleep(1)

    summaries = [r[0] for r in results if r]
    sentiments = [r[1] for r in results if r]
    combined_summary = " ".join([s for s in summaries if s and "Error" not in s]) or "No insights available"
    valid_sentiments = [s for s in sentiments if s in ["Positive", "Negative", "Neutral"]]
    combined_sentiment = max(set(valid_sentiments), key=valid_sentiments.count) if valid_sentiments else "Unknown"
    return [combined_summary, combined_sentiment]

def process_chunk_getcustomerdetails(chunk, chunk_index, total_chunks):
    start_time = time.time()
    low_info_patterns = [
        r'^(Speaker[12]: (ठीक है|धन्यवाद|अलविदा|sir|hello|hi|bye)\.? ?)+$',
        r'^\s*$'
    ]
    if any(re.match(pattern, chunk.strip(), re.IGNORECASE) for pattern in low_info_patterns):
        logger.info(f"Skipping low-information chunk {chunk_index+1}/{total_chunks}: {chunk[:50]}...")
        return chunk_index, None

    body = {
        "input": f"""
        Analyze the following conversation transcript, which may contain English and Hindi text, to determine the caller's tone/emotion, customer's tone/emotion, customer's intent, and customer's urgency. Assume Speaker1 is the agent and Speaker2 is the customer.
        - Caller tone/emotion: Exactly one word from 'Rude', 'Polite', 'Neutral'.
        - Customer tone/emotion: Exactly one word from 'Interested', 'Just enquired'.
        - Customer intent: A short phrase (1-2 words) like 'Purchase', 'Complaint', 'Inquiry'.
        - Customer urgency: Exactly one word from 'High', 'Medium', 'Low'.
        Output format:
        Caller Tone: [Rude|Polite|Neutral]
        Customer Tone: [Interested|Just enquired]
        Customer Intent: [Short phrase]
        Customer Urgency: [High|Medium|Low]
        Transcript:
        {chunk or 'No transcription available'}
        """,
        "parameters": {
            "decoding_method": "greedy",
            "max_new_tokens": 200,
            "min_new_tokens": 20,
            "stop_sequences": ["/"],
            "repetition_penalty": 1.05,
            "temperature": 0.3
        },
        "model_id": WATSONX_MODEL_ID,
        "project_id": WATSONX_PROJECT_ID
    }
    headers = {
        "Accept": "application/json",
        "Content-Type": "application/json",
        "Authorization": f"Bearer {access_token()}"
    }
    try:
        logger.info(f"Thread started for GetCustomerDetails chunk {chunk_index+1}/{total_chunks} with input length: {len(chunk)}")
        with create_watsonx_session() as session:
            response = session.post(WATSONX_URL, headers=headers, json=body, timeout=(30, 300))
            response.raise_for_status()
            result = response.json()['results'][0]['generated_text']
        logger.info(f"Thread completed for GetCustomerDetails chunk {chunk_index+1}/{total_chunks} in {time.time() - start_time:.2f}s")
        with open('app.log', 'a', encoding='utf-8') as f:
            f.write(f"{datetime.now()} - GetCustomerDetails chunk {chunk_index+1} response: {result}\n")

        caller_tone = "Unknown"
        customer_tone = "Unknown"
        intent = "Unknown"
        urgency = "Unknown"
        lines = result.split('\n')
        for line in lines:
            line = line.strip()
            if line.startswith("Caller Tone:"):
                tone = line[len("Caller Tone:"):].strip().split()[0]
                caller_tone = tone if tone in ["Rude", "Polite", "Neutral"] else "Unknown"
            elif line.startswith("Customer Tone:"):
                tone = line[len("Customer Tone:"):].strip().split()[0]
                customer_tone = tone if tone in ["Interested", "Just enquired"] else "Unknown"
            elif line.startswith("Customer Intent:"):
                intent = line[len("Customer Intent:"):].strip()
                intent = intent if len(intent.split()) <= 2 else "Unknown"
            elif line.startswith("Customer Urgency:"):
                urgency = line[len("Customer Urgency:"):].strip().split()[0]
                urgency = urgency if urgency in ["High", "Medium", "Low"] else "Unknown"

        return chunk_index, {
            "caller_tone": caller_tone,
            "customer_tone": customer_tone,
            "intent": intent,
            "urgency": urgency
        }
    except requests.RequestException as e:
        logger.error(f"Failed to get customer details for chunk {chunk_index+1}: {e}")
        return chunk_index, None

def GetCustomerDetails(trans):
    chunks = chunk_transcript(trans, max_chunk_length=800)
    details_results = [None] * len(chunks)

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = [
            executor.submit(process_chunk_getcustomerdetails, chunk, i, len(chunks))
            for i, chunk in enumerate(chunks)
        ]
        for future in futures:
            chunk_index, result = future.result()
            details_results[chunk_index] = result
            time.sleep(1)

    valid_results = [r for r in details_results if r is not None]
    if not valid_results:
        return {
            "caller_tone": "Unknown",
            "customer_tone": "Unknown",
            "intent": "Unknown",
            "urgency": "Unknown"
        }

    caller_tones = [r["caller_tone"] for r in valid_results if r["caller_tone"] != "Unknown"]
    customer_tones = [r["customer_tone"] for r in valid_results if r["customer_tone"] != "Unknown"]
    intents = [r["intent"] for r in valid_results if r["intent"] != "Unknown"]
    urgencies = [r["urgency"] for r in valid_results if r["urgency"] != "Unknown"]

    combined_caller_tone = max(set(caller_tones), key=caller_tones.count) if caller_tones else "Unknown"
    combined_customer_tone = max(set(customer_tones), key=customer_tones.count) if customer_tones else "Unknown"
    combined_intent = max(set(intents), key=intents.count) if intents else "Unknown"
    combined_urgency = max(set(urgencies), key=urgencies.count) if urgencies else "Unknown"

    return {
        "caller_tone": combined_caller_tone,
        "customer_tone": combined_customer_tone,
        "intent": combined_intent,
        "urgency": combined_urgency
    }

@app.route('/download_json')
def download_json():
    try:
        if 'json_path' in session and os.path.exists(session['json_path']):
            return send_file(session['json_path'], as_attachment=True, download_name=session['json_filename'])
        logger.warning("No JSON file available for download")
        return redirect(url_for('index'))
    except Exception as e:
        logger.error(f"Error downloading JSON: {e}")
        return redirect(url_for('index'))

@app.route('/process_all', methods=['GET'])
def process_all():
    try:
        Thread(target=process_and_push_all_jsons, kwargs={'max_workers': 10, 'batch_size': 100}).start()
        logger.info("Batch processing initiated in background")
        return jsonify({"status": "success", "message": "Batch processing started. Check logs for details."}), 200
    except Exception as e:
        logger.error(f"Error initiating batch processing: {e}")
        return jsonify({"error": "Failed to start batch processing", "details": str(e)}), 500

@app.route('/pause_process', methods=['GET'])
def pause_process():
    global PAUSE_PROCESSING
    try:
        PAUSE_PROCESSING = True
        logger.info("Pause request received, will pause after current batch")
        return jsonify({"status": "success", "message": "Batch processing will pause after the current batch."}), 200
    except Exception as e:
        logger.error(f"Error pausing batch processing: {e}")
        return jsonify({"error": "Failed to pause batch processing", "details": str(e)}), 500

@app.route('/resume_process', methods=['GET'])
def resume_process():
    global PAUSE_PROCESSING
    try:
        if os.path.exists(STATE_FILE):
            PAUSE_PROCESSING = False
            Thread(target=process_and_push_all_jsons, kwargs={'max_workers': 10, 'batch_size': 100}).start()
            logger.info("Resume request received, batch processing resumed")
            return jsonify({"status": "success", "message": "Batch processing resumed."}), 200
        else:
            logger.warning("No paused state found to resume")
            return jsonify({"error": "No paused state found", "message": "Start a new batch process with /process_all."}), 400
    except Exception as e:
        logger.error(f"Error resuming batch processing: {e}")
        return jsonify({"error": "Failed to resume batch processing", "details": str(e)}), 500

@app.route('/push_to_salesforce', methods=['GET'])
def push_to_salesforce_route():
    try:
        if 'json_path' not in session or not os.path.exists(session['json_path']):
            logger.warning("No JSON file available to push to Salesforce")
            flash("No processed JSON file available to push.", "danger")
            return redirect(url_for('index'))
        
        if 'last_processed' not in session:
            logger.warning("No last processed file found in session")
            flash("No file selected for pushing to Salesforce.", "danger")
            return redirect(url_for('index'))
        
        file_key = session['last_processed']
        with open(session['json_path'], 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        success = push_to_salesforce(data, file_key)
        if success:
            logger.info(f"Successfully pushed {file_key} to Salesforce via UI")
            flash("Successfully pushed data to Salesforce.", "success")
        else:
            logger.error(f"Failed to push {file_key} to Salesforce via UI")
            flash("Failed to push data to Salesforce. Check logs for details.", "danger")
        
        return redirect(url_for('index'))
    except Exception as e:
        logger.error(f"Error pushing JSON to Salesforce: {e}")
        flash(f"Error pushing to Salesforce: {str(e)}", "danger")
        return redirect(url_for('index'))

@app.route('/status', methods=['GET'])
def status():
    try:
        processed_files, failed_files, current_batch_start, total_files = load_batch_state()
        return jsonify({
            "status": "success",
            "processed": len(processed_files),
            "failed": len(failed_files),
            "total": total_files,
            "current_batch_start": current_batch_start,
            "is_paused": PAUSE_PROCESSING,
            "state_file_exists": os.path.exists(STATE_FILE)
        }), 200
    except Exception as e:
        logger.error(f"Error retrieving batch status: {e}")
        return jsonify({
            "status": "error",
            "message": "Failed to retrieve batch status",
            "details": str(e)
        }), 500

if __name__ == '__main__':
    try:
        port = 8002
        logger.info(f"Starting Flask app on port {port}")
        app.run(debug=False, host='0.0.0.0', port=port)
    except Exception as e:
        logger.error(f"Failed to start Flask app: {e}")
        raise