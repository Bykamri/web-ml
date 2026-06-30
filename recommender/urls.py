from django.urls import path

from .views import RecommendationView

app_name = "recommender"

urlpatterns = [
    path("", RecommendationView.as_view(), name="index"),
]
