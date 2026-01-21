# gunicorn_config.py
workers = 2
threads = 4
timeout = 300
worker_class = "gthread"
loglevel = "info"