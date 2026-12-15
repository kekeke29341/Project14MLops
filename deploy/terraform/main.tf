# AWS resources for the sensor-fault MLOps pipeline.
# Apply with: terraform init && terraform plan && terraform apply
# (This configuration has not been applied to a live AWS account in this repository.)

terraform {
  required_version = ">= 1.5"
  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "~> 5.0"
    }
  }
}

provider "aws" {
  region = var.region
}

variable "region" {
  type        = string
  default     = "ap-northeast-1"
  description = "AWS region"
}

variable "project_name" {
  type        = string
  default     = "mlops-sensor-pipeline"
  description = "Prefix for resource names"
}

variable "bucket_name" {
  type        = string
  default     = "mlops-sensor-data"
  description = "Globally unique S3 bucket name for raw data, features and models"
}

locals {
  tags = {
    Project   = var.project_name
    ManagedBy = "terraform"
  }
}

# --- Data lake bucket ---------------------------------------------------------

resource "aws_s3_bucket" "data" {
  bucket = var.bucket_name
  tags   = local.tags
}

resource "aws_s3_bucket_versioning" "data" {
  bucket = aws_s3_bucket.data.id
  versioning_configuration {
    status = "Enabled"
  }
}

resource "aws_s3_bucket_server_side_encryption_configuration" "data" {
  bucket = aws_s3_bucket.data.id
  rule {
    apply_server_side_encryption_by_default {
      sse_algorithm = "AES256"
    }
  }
}

resource "aws_s3_bucket_public_access_block" "data" {
  bucket                  = aws_s3_bucket.data.id
  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# --- Container image registry for custom processing / training images --------
# The default pipeline spec uses the AWS-managed scikit-learn image; this ECR
# repository is for a self-built image and is not referenced by the default spec.

resource "aws_ecr_repository" "pipeline" {
  name                 = "${var.project_name}/sensor-fault-pipeline"
  image_tag_mutability = "IMMUTABLE"
  image_scanning_configuration {
    scan_on_push = true
  }
  tags = local.tags
}

# --- SageMaker execution role ------------------------------------------------

data "aws_iam_policy_document" "sagemaker_assume_role" {
  statement {
    actions = ["sts:AssumeRole"]
    principals {
      type        = "Service"
      identifiers = ["sagemaker.amazonaws.com"]
    }
  }
}

resource "aws_iam_role" "sagemaker" {
  # Matches the default role name used by mlops_pipeline/sagemaker_spec.py
  name               = "SageMakerExecutionRole"
  assume_role_policy = data.aws_iam_policy_document.sagemaker_assume_role.json
  tags               = local.tags
}

data "aws_iam_policy_document" "pipeline_s3_access" {
  statement {
    actions   = ["s3:GetObject", "s3:PutObject", "s3:ListBucket"]
    resources = [aws_s3_bucket.data.arn, "${aws_s3_bucket.data.arn}/*"]
  }
  statement {
    actions   = ["ecr:GetAuthorizationToken", "ecr:BatchGetImage", "ecr:GetDownloadUrlForLayer"]
    resources = ["*"]
  }
  statement {
    actions   = ["logs:CreateLogGroup", "logs:CreateLogStream", "logs:PutLogEvents"]
    resources = ["*"]
  }
}

resource "aws_iam_role_policy" "sagemaker" {
  name   = "${var.project_name}-sagemaker-policy"
  role   = aws_iam_role.sagemaker.id
  policy = data.aws_iam_policy_document.pipeline_s3_access.json
}

output "bucket_name" {
  value = aws_s3_bucket.data.bucket
}

output "sagemaker_role_arn" {
  value = aws_iam_role.sagemaker.arn
}

output "ecr_repository_url" {
  value = aws_ecr_repository.pipeline.repository_url
}
