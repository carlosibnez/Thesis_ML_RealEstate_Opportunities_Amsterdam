from django.http import JsonResponse
from django.db import connection
from django.views.decorators.http import require_GET
from django.views.decorators.cache import never_cache

@never_cache
@require_GET
def health_check(request):
    """
    Simple health check endpoint
    Returns 200 OK if the service is running and the DB is reachable

    Usage in Docker:
        HEALTHCHECK CMD curl -f http://localhost:8000/health/ || exit 1
    """
    try:
        # Test database connection
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")
        
        return JsonResponse({
            'status': 'ok',
            'database': 'connected'
        }, status=200)
    
    except Exception as e:
        return JsonResponse({
            'status': 'error',
            'database': 'disconnected',
            'error': str(e)
        }, status=503)

@never_cache
@require_GET
def readiness_check(request):
    """
    Readiness check for Kubernetes/orchestration
    Checks whether the service is ready to accept traffic
    """
    from properties.models import Property

    try:
        # Verify database connection and basic query
        with connection.cursor() as cursor:
            cursor.execute("SELECT 1")

        # Check whether we can query the main table
        Property.objects.exists()
        
        return JsonResponse({
            'status': 'ready',
            'database': 'ok',
            'models': 'ok'
        }, status=200)
    
    except Exception as e:
        return JsonResponse({
            'status': 'not_ready',
            'error': str(e)
        }, status=503)
