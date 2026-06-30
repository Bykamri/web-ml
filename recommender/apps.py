from django.apps import AppConfig


class RecommenderConfig(AppConfig):
    default_auto_field = "django.db.models.BigAutoField"
    name = "recommender"

    def ready(self):
        # Muat dataset & latih scaler sekali saat server start,
        # supaya request pertama tidak lambat menunggu load CSV 83rb baris.
        from .ml.engine import get_engine
        get_engine()
