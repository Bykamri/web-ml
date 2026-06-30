from django.views.generic import FormView

from .forms import RecommendationForm
from .ml.engine import RecommendationError, get_engine


class RecommendationView(FormView):
    """Halaman tunggal: form input 4 parameter -> hasil rekomendasi KNN."""

    template_name = "recommender/index.html"
    form_class = RecommendationForm

    def form_valid(self, form):
        engine = get_engine()
        data = form.cleaned_data
        context = self.get_context_data(form=form)
        try:
            result = engine.recommend(
                topik=data["topic"],
                jam_per_hari=data["hours_per_day"],
                level_user=int(data["level"]),
                harga_min=data["budget_min"],
                harga_max=data["budget_max"],
            )
            context["result"] = result
            context["query"] = data
        except RecommendationError as exc:
            form.add_error(None, str(exc))
            context["form"] = form
        return self.render_to_response(context)
