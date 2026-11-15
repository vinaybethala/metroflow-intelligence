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

    # Prediction Model Workflows
    path('TrainMLP', views.TrainMLP, name="TrainMLP"),
    path('TrainAFFN', views.TrainAFFN, name="TrainAFFN"),
    path('TrainLSTM', views.TrainLSTM, name="TrainLSTM"),

    # Benchmark & Performance Comparison
    path('Graphs', views.Graphs, name="Graphs"),
    path('comparison', views.Graphs, name="comparison"),

    # Legacy routes
    path('Aboutus.html', views.Aboutus, name="Aboutus"),

    # Direct static CSS fallback routes
    path('style.css', views.serve_css, name="serve_css"),
    path('static/style.css', views.serve_css, name="serve_static_css"),
]
