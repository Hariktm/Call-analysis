FROM python:3.11-slim

WORKDIR /app

# Copy requirements file and install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application files
COPY main.py .
COPY gunicorn_config.py .

# Copy static files (index.html should be in static/ directory for Flask's send_static_file)
COPY templates/index.html templates/index.html

# Expose the port
EXPOSE 8002

# Set environment variable for Flask
ENV FLASK_ENV=production

# Run the application with gunicorn
CMD ["gunicorn", "--config", "gunicorn_config.py", "--bind", "0.0.0.0:8002", "main:app"]