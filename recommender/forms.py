from django import forms

from .ml.engine import LEVEL_LABELS, get_engine


class RecommendationForm(forms.Form):
    topic = forms.ChoiceField(
        label="Topik yang ingin dipelajari",
        choices=[],  # diisi saat __init__ dari daftar topik dataset
        widget=forms.Select(attrs={"class": "field-input", "id": "id_topic"}),
    )
    hours_per_day = forms.FloatField(
        label="Durasi belajar per hari (jam)",
        min_value=0.25,
        max_value=16,
        initial=2,
        widget=forms.NumberInput(attrs={
            "class": "field-input", "step": "0.25", "placeholder": "contoh: 2",
        }),
    )
    level = forms.ChoiceField(
        label="Level yang diinginkan",
        choices=[(str(k), v) for k, v in LEVEL_LABELS.items()],
        initial="1",
        widget=forms.Select(attrs={"class": "field-input"}),
    )
    budget_min = forms.IntegerField(
        label="Budget minimum (Rp)",
        min_value=0,
        initial=0,
        widget=forms.NumberInput(attrs={"class": "field-input", "placeholder": "0"}),
    )
    budget_max = forms.IntegerField(
        label="Budget maksimum (Rp)",
        min_value=0,
        initial=300000,
        widget=forms.NumberInput(attrs={"class": "field-input", "placeholder": "300000"}),
    )

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        engine = get_engine()
        self.fields["topic"].choices = [(t, t) for t in engine.topics_sorted]

    def clean(self):
        cleaned = super().clean()
        bmin = cleaned.get("budget_min")
        bmax = cleaned.get("budget_max")
        if bmin is not None and bmax is not None and bmin > bmax:
            raise forms.ValidationError(
                "Budget minimum tidak boleh lebih besar dari budget maksimum."
            )
        return cleaned
