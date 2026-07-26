import logging

from rest_framework import serializers

from .models import Property, PropertyImage, MLModel, Prediction, NeighborhoodStats

# Configure logger
logger = logging.getLogger(__name__)


class PropertyImageSerializer(serializers.ModelSerializer):
    class Meta:
        model = PropertyImage
        fields = ['id', 'property', 'image_url', 'order']

class PropertySerializer(serializers.ModelSerializer):
    images = PropertyImageSerializer(many=True, read_only=True)
    price_per_sqm = serializers.FloatField(read_only=True)
    
    class Meta:
        model = Property
        fields = '__all__'
    
    def create(self, validated_data):
        """Create property with images, with error handling"""
        # Get image data
        images_data = []
        if self.context.get('request'):
            request_data = self.context['request'].data
            images_data = request_data.get('images', [])

            # Validate that images_data is a list
            if not isinstance(images_data, list):
                raise serializers.ValidationError({
                    'images': 'Must be a list of image URLs'
                })

        # Create property
        try:
            property_obj = Property.objects.create(**validated_data)
        except Exception as e:
            raise serializers.ValidationError({
                'error': f'Error creating the property: {str(e)}'
            })

        # Create images with validation
        for idx, img_data in enumerate(images_data):
            try:
                # Extract URL if it is a dictionary, or use it directly if it is a string
                img_url = img_data.get('image_url', img_data) if isinstance(img_data, dict) else img_data

                if not img_url or not isinstance(img_url, str):
                    continue  # Skip invalid images

                PropertyImage.objects.create(
                    property=property_obj,
                    image_url=img_url,
                    order=idx
                )
            except Exception as e:
                # Log the error but do not fail the property creation
                logger.warning(f"Could not fetch image {idx} for property {property_obj.id}: {e}")
                continue

        return property_obj

class MLModelSerializer(serializers.ModelSerializer):
    class Meta:
        model = MLModel
        fields = '__all__'

class PredictionSerializer(serializers.ModelSerializer):
    property_title = serializers.CharField(source='property.title', read_only=True)
    model_name = serializers.CharField(source='ml_model.name', read_only=True)
    
    class Meta:
        model = Prediction
        fields = '__all__'

class NeighborhoodStatsSerializer(serializers.ModelSerializer):
    class Meta:
        model = NeighborhoodStats
        fields = '__all__'
