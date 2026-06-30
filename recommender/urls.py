from django.urls import path

from .views import RecommendationView, VisualisasiView

app_name = "recommender"

urlpatterns = [
    path("", RecommendationView.as_view(), name="index"),
    path("visualisasi/", VisualisasiView.as_view(), name="visualisasi"),
]
