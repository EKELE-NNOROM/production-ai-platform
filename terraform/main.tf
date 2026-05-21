# Example GCP-style IaC skeleton (BRD §13).
# Extend with remote state, VPC, Cloud Run, and Secret Manager in real deployments.

terraform {
  required_version = ">= 1.5.0"
  required_providers {
    google = {
      source  = "hashicorp/google"
      version = "~> 5.0"
    }
  }
}

variable "project_id" {
  description = "GCP project ID"
  type        = string
  default     = "your-gcp-project"
}

variable "region" {
  default = "northamerica-northeast1"
}

variable "service_name" {
  default = "enterprise-ai-platform"
}

# Cloud Run v2 service — API container from Artifact Registry
resource "google_cloud_run_v2_service" "api" {
  name     = var.service_name
  location = var.region
  project  = var.project_id

  template {
    containers {
      image = "gcr.io/${var.project_id}/${var.service_name}:latest"
      ports {
        container_port = 8000
      }
      env {
        name  = "VECTOR_STORE_BACKEND"
        value = "qdrant"
      }
      resources {
        limits = {
          cpu    = "2"
          memory = "4Gi"
        }
      }
    }
    scaling {
      min_instance_count = 1
      max_instance_count = 10
    }
  }

  ingress = "INGRESS_TRAFFIC_ALL"
}

output "cloud_run_uri" {
  value = google_cloud_run_v2_service.api.uri
}
