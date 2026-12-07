from django.urls import path
from . import views

urlpatterns = [
    # Landing & Authentication
    path('', views.index, name="home"),
    path('index.html', views.index, name="index"),
    path('AdminLogin.html', views.AdminLogin, name="AdminLogin"),
    path('AdminLoginAction', views.AdminLoginAction, name="AdminLoginAction"),
    path('logout', views.Logout, name="Logout"),

    # Executive Dashboard
    path('dashboard', views.AdminScreen, name="dashboard"),
    path('AdminScreen.html', views.AdminScreen, name="AdminScreen"),

    # Dataset Management
    path('LoadDataset', views.LoadDataset, name="LoadDataset"),
    path('LoadDatasetAction', views.LoadDatasetAction, name="LoadDatasetAction"),
    path('dataset', views.LoadDataset, name="dataset"),

    # Primary Prediction Model Pages
    path('TrainMLP', views.TrainMLP, name="TrainMLP"),
    path('TrainAFFN', views.TrainAFFN, name="TrainAFFN"),
    path('TrainLSTM', views.TrainLSTM, name="TrainLSTM"),

    # Benchmark, Ablation, History, & Export Pages
    path('Graphs', views.Graphs, name="Graphs"),
    path('comparison', views.Graphs, name="comparison"),
    path('benchmarks', views.AdvancedBenchmarks, name="benchmarks"),
    path('ablation', views.AblationStudy, name="ablation"),
    path('experiments', views.ExperimentHistory, name="experiments"),
    path('export', views.ResearchExport, name="export"),
    path('export/download/<str:filename>', views.download_export, name="download_export"),

    # Cached Research Figures
    path('figures/<str:filename>', views.serve_figure, name="serve_figure"),

    # JSON APIs & Controlled Background Jobs
    path('api/health', views.api_health, name="api_health"),
    path('api/results', views.api_results, name="api_results"),
    path('api/predict', views.api_predict, name="api_predict"),
    path('api/jobs/status', views.api_job_status, name="api_job_status"),
    path('api/jobs/start', views.api_job_start, name="api_job_start"),
    path('api/jobs/cancel', views.api_job_cancel, name="api_job_cancel"),

    # Legacy routes
    path('Aboutus.html', views.Aboutus, name="Aboutus"),

    # Direct static CSS fallback routes
    path('style.css', views.serve_css, name="serve_css"),
    path('static/style.css', views.serve_css, name="serve_static_css"),
]
