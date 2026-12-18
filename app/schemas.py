"""Request/response schemas for the Heart Disease prediction API."""

from pydantic import BaseModel, Field


class HeartDiseaseInput(BaseModel):
    """Features for one patient (13 features from the Kaggle dataset)."""

    age: int = Field(..., ge=1, le=120, examples=[52], description="Age in years")
    sex: int = Field(..., ge=0, le=1, examples=[1], description="1 = male, 0 = female")
    cp: int = Field(
        ..., ge=0, le=3, examples=[0],
        description="Chest pain type (0-3)",
    )
    trestbps: float = Field(
        ..., gt=0, examples=[125], description="Resting blood pressure (mm Hg)"
    )
    chol: float = Field(
        ..., gt=0, examples=[212], description="Serum cholesterol (mg/dl)"
    )
    fbs: int = Field(
        ..., ge=0, le=1, examples=[0],
        description="Fasting blood sugar > 120 mg/dl (1 = true, 0 = false)",
    )
    restecg: int = Field(
        ..., ge=0, le=2, examples=[1],
        description="Resting electrocardiographic results (0-2)",
    )
    thalach: float = Field(
        ..., gt=0, examples=[168],
        description="Maximum heart rate achieved",
    )
    exang: int = Field(
        ..., ge=0, le=1, examples=[0],
        description="Exercise induced angina (1 = yes, 0 = no)",
    )
    oldpeak: float = Field(
        ..., ge=0, examples=[1.0],
        description="ST depression induced by exercise relative to rest",
    )
    slope: int = Field(
        ..., ge=0, le=3, examples=[2],
        description="Slope of the peak exercise ST segment",
    )
    ca: int = Field(
        ..., ge=0, le=3, examples=[2],
        description="Number of major vessels (0-3) colored by fluoroscopy",
    )
    thal: int = Field(
        ..., ge=0, le=7, examples=[3],
        description="Thalassemia value from the dataset",
    )


class PredictionResponse(BaseModel):
    """Prediction returned by POST /predict."""

    heart_disease: bool = Field(
        ..., description="True if the model predicts presence of heart disease"
    )
    prediction: int = Field(..., description="Predicted class: 1 = disease, 0 = no disease")
    probability: float | None = Field(
        default=None,
        description="Model probability of heart disease (class 1), if available",
    )
