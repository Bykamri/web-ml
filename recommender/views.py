import json

from django.views.generic import FormView, TemplateView

from .forms import RecommendationForm
from .ml.engine import LEVEL_LABELS, RecommendationError, get_engine


class RecommendationView(FormView):
    """Halaman utama: form input -> hasil rekomendasi KNN."""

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

            # Simpan ke session untuk halaman visualisasi
            all_courses = [result.anchor] + list(result.learning_path)
            self.request.session["viz_courses"] = all_courses
            self.request.session["viz_query"] = {
                "topic": data["topic"],
                "hours_per_day": data["hours_per_day"],
                "level": int(data["level"]),
                "budget_min": data["budget_min"],
                "budget_max": data["budget_max"],
            }
            self.request.session["viz_pool"]        = getattr(result, "pool_scatter", [])
            self.request.session["viz_query_point"] = getattr(result, "query_point", {})
            context["has_viz"] = True
        except RecommendationError as exc:
            form.add_error(None, str(exc))
            context["form"] = form
        return self.render_to_response(context)


class VisualisasiView(TemplateView):
    """Halaman visualisasi KNN: spider chart + scatter plot."""

    template_name = "recommender/visualisasi.html"

    def _normalize(self, values):
        """Normalkan list ke rentang 0-100."""
        mn, mx = min(values), max(values)
        if mx == mn:
            return [50] * len(values)
        return [round((v - mn) / (mx - mn) * 100, 1) for v in values]

    def get_context_data(self, **kwargs):
        ctx = super().get_context_data(**kwargs)
        courses     = self.request.session.get("viz_courses")
        query       = self.request.session.get("viz_query")
        pool        = self.request.session.get("viz_pool", [])
        query_point = self.request.session.get("viz_query_point", {})

        if not courses or not query:
            ctx["no_data"] = True
            return ctx

        # --- Data mentah per course ---
        titles      = [c["title"][:40] + ("…" if len(c["title"]) > 40 else "") for c in courses]
        levels      = [{"Beginner": 1, "Intermediate": 2, "Expert": 3, "All Levels": 4}.get(c["level"], 1) for c in courses]
        prices      = [c["price"] for c in courses]
        durations   = [c["duration_minutes"] for c in courses]
        ratings     = [c["rating"] if c["rating"] else 0 for c in courses]
        est_days    = [c["estimated_days"] for c in courses]

        # --- Titik query user (untuk radar) ---
        q_price_mid = (query["budget_min"] + query["budget_max"]) / 2

        # --- Normalisasi untuk radar (semua course + titik query) ---
        all_levels    = levels    + [query["level"]]
        all_prices    = prices    + [q_price_mid]
        all_durations = durations + [sum(durations) / len(durations)]  # query = median
        all_ratings   = ratings   + [sum(r for r in ratings if r) / max(len([r for r in ratings if r]), 1)]

        nl = self._normalize(all_levels)
        np_ = self._normalize(all_prices)
        nd = self._normalize(all_durations)
        nr = self._normalize(all_ratings)

        # Dataset radar: setiap course = satu dataset
        radar_datasets = []
        colors = [
            "rgba(227,162,60,1)",    # gold - anchor
            "rgba(111,169,139,0.85)", "rgba(100,150,220,0.8)",
            "rgba(200,100,60,0.8)",  "rgba(150,120,200,0.8)",
            "rgba(80,180,150,0.8)",  "rgba(220,150,80,0.8)",
        ]
        for i, title in enumerate(titles):
            radar_datasets.append({
                "label": title,
                "data": [nl[i], np_[i], nd[i], nr[i]],
                "borderColor": colors[i % len(colors)],
                "backgroundColor": colors[i % len(colors)].replace("1)", "0.08)").replace("0.8)", "0.08)").replace("0.85)", "0.08)"),
                "pointBackgroundColor": colors[i % len(colors)],
                "borderWidth": 2 if i == 0 else 1.5,
            })

        # Titik query user
        radar_datasets.append({
            "label": "Query kamu",
            "data": [nl[-1], np_[-1], nd[-1], nr[-1]],
            "borderColor": "rgba(255,255,255,0.9)",
            "backgroundColor": "rgba(255,255,255,0.05)",
            "pointBackgroundColor": "rgba(255,255,255,1)",
            "borderWidth": 2.5,
            "borderDash": [5, 4],
        })

        # --- Scatter data (Durasi vs Estimasi Hari, koordinat sederhana) ---
        scatter_data = []
        for i, c in enumerate(courses):
            scatter_data.append({
                "x":         c["duration_minutes"],
                "y":         c["estimated_days"],
                "label":     titles[i],
                "isAnchor":  i == 0,
                "est":       c["estimated_days"],
                "rating":    c["rating"],
                "duration":  c["duration_minutes"],
                "level_name": c["level"],
            })

        ctx.update({
            "query":              query,
            "courses":            courses,
            "radar_datasets_json": json.dumps(radar_datasets),
            "scatter_data_json":  json.dumps(scatter_data),
            "pool_scatter_json":  json.dumps(pool),
            "query_point_json":   json.dumps(query_point),
            "level_labels": json.dumps({1: "Beginner", 2: "Intermediate", 3: "Expert", 4: "All Levels"}),
            "course_count": len(courses),
            "pool_count":   len(pool),
        })
        return ctx
