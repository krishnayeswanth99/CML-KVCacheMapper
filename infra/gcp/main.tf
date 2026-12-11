# One L4 VM for the presentation-day checks (scripts/gcp_remote.sh).
#   cd infra/gcp
#   terraform init
#   terraform apply                       # zone defaults to us-east4-a
#   terraform apply -var zone=us-east1-b  # if that zone has no L4 free (see the zone list below)
#   terraform destroy                     # deletes the VM and its disk; billing stops
# Auth: application-default credentials (gcloud auth application-default login, kp3487@nyu.edu).

terraform {
  required_providers {
    google = { source = "hashicorp/google", version = "~> 6.0" }
  }
}

variable "project" { default = "cml-hw1" }
# L4 zones in the US: us-east4-a/c, us-east1-b/c/d, us-central1-a/b/c, us-west1-a/b/c, us-west4-a/c
variable "zone" { default = "us-east4-a" }
variable "disk_gb" { default = 200 }

provider "google" {
  project = var.project
  zone    = var.zone
}

resource "google_compute_instance" "kvx_l4" {
  name         = "kvx-l4"
  machine_type = "g2-standard-16" # 1x L4 (24 GB), 16 vCPU, 64 GB RAM: the fit needs ~64 GB, like the A100 job

  boot_disk {
    initialize_params {
      image = "projects/deeplearning-platform-release/global/images/family/common-cu129-ubuntu-2204-nvidia-580"
      size  = var.disk_gb # calibration ~35-40 GB; low-mem eval KV stash can add ~70 GB
      type  = "pd-balanced"
    }
    auto_delete = true
  }

  network_interface {
    network = "default"
    access_config {} # external IP, for gcloud compute ssh/scp
  }

  scheduling {
    on_host_maintenance = "TERMINATE" # required for GPUs
    automatic_restart   = false
  }

  metadata = {
    install-nvidia-driver = "True"
  }
}

output "zone" { value = var.zone }
output "name" { value = google_compute_instance.kvx_l4.name }
