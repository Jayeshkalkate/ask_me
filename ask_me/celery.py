"""Celery application for asynchronous document extraction and reminders."""
import os
from celery import Celery

os.environ.setdefault("DJANGO_SETTINGS_MODULE", "ask_me.settings")
app = Celery("ask_me")
app.config_from_object("django.conf:settings", namespace="CELERY")
app.autodiscover_tasks()
