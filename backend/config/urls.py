from django.contrib import admin
from django.urls import path, include
from django.conf import settings
from django.conf.urls.static import static
from config.health import health_check, readiness_check

urlpatterns = [
    path('admin/', admin.site.urls),
    path('api/', include('properties.urls')),
    path('health/', health_check, name='health_check'),
    path('readiness/', readiness_check, name='readiness_check'),
]

# Serve media files in development
if settings.DEBUG:
    urlpatterns += static(settings.MEDIA_URL, document_root=settings.MEDIA_ROOT)
    urlpatterns += static(settings.STATIC_URL, document_root=settings.STATIC_ROOT)

# Configure admin titles
admin.site.site_header = "TFM - Amsterdam Properties "
admin.site.site_title = "Amsterdam Properties"
admin.site.index_title = "Administration Panel"
