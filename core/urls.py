# core/urls.py
from django.urls import path
from . import views
from . import views_offline

app_name = "core"

urlpatterns = [
    path("", views.homepage, name="index"),
    path("upload/", views.upload_document, name="upload"),
    path("document/<int:pk>/", views.document_detail, name="document_detail"),
    path("document/<int:pk>/file/", views.document_file_preview, name="document_file_preview"),
    path("document/<int:pk>/status/", views.document_processing_status, name="document_processing_status"),
    path("document/<int:pk>/export.pdf", views.export_document_pdf, name="export_document_pdf"),
    path("document/<int:pk>/export.json", views.export_document_json, name="export_document_json"),
    path("document/<int:pk>/edit/", views.edit_document, name="edit_document"),
    path(
        "document/<int:pk>/reprocess/",
        views.reprocess_document,
        name="reprocess_document",
    ),
    path("document/<int:pk>/delete/", views.delete_document, name="delete_document"),
    path("documents/", views.document_library, name="document_library"),
    path("api/chat/", views.chat_api, name="chat_api"),
    path(
        "documents/search/", views.search_document_field, name="search_document_field"
    ),
    path("documents/export/", views.export_documents, name="export_documents"),
    path("privacy/delete-my-data/", views.delete_my_data, name="delete_my_data"),

    # Shareable, expiring document links
    path("document/<int:pk>/share/", views.create_share_link, name="manage_share_links"),
    path("document/<int:pk>/share/<int:link_id>/revoke/", views.revoke_share_link, name="revoke_share_link"),
    path("share/<uuid:token>/", views.view_shared_document, name="view_shared_document"),

    # Offline API endpoints
    path('api/offline/upload/', views_offline.offline_upload, name='offline_upload'),
    path('api/offline/documents/', views_offline.offline_documents_api, name='offline_documents_api'),

    path('api/base64-upload/', views.handle_base64_upload, name='base64_upload'),
    path('api/document-quality/<int:pk>/', views.analyze_document_quality, name='document_quality'),
    path('system-status/', views.system_status, name='system_status'),
]
