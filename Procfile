web: python manage.py migrate --noinput && python manage.py collectstatic --noinput && gunicorn ask_me.wsgi:application --bind 0.0.0.0:$PORT --workers 2 --threads 2 --timeout 120
worker: celery -A ask_me worker --loglevel=INFO --concurrency=2
beat: celery -A ask_me beat --loglevel=INFO
