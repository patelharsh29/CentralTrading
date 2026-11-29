# AWS foundation for Central Trading.
#
#   VPC (3 AZs, private subnets for data, public for load balancers)
#   EKS  - runs api, web, rebalancer, sentiment workers (infra/k8s)
#   RDS  - PostgreSQL 16 for accounts, strategies, bars, news
#   ElastiCache Redis - cache + Redis Streams event bus
#   MSK  - optional Kafka (enable_msk) once event volume outgrows Redis
#   ECR  - container registries for the api and web images
#
# RDS doesn't offer the TimescaleDB extension. The app detects that and uses
# plain Postgres tables. Point DATABASE_URL at Timescale Cloud instead if
# you want hypertables in production.

terraform {
  required_version = ">= 1.6"
  required_providers {
    aws = { source = "hashicorp/aws", version = "~> 5.70" }
  }
  # backend "s3" { bucket = "central-trading-tfstate", key = "prod/terraform.tfstate", region = "us-east-2" }
}

provider "aws" {
  region = var.region
  default_tags { tags = { Project = "central-trading", Environment = var.environment } }
}

data "aws_availability_zones" "available" { state = "available" }

locals {
  name = "central-trading-${var.environment}"
  azs  = slice(data.aws_availability_zones.available.names, 0, 3)
}

module "vpc" {
  source  = "terraform-aws-modules/vpc/aws"
  version = "~> 5.13"

  name            = local.name
  cidr            = "10.40.0.0/16"
  azs             = local.azs
  private_subnets = ["10.40.1.0/24", "10.40.2.0/24", "10.40.3.0/24"]
  public_subnets  = ["10.40.101.0/24", "10.40.102.0/24", "10.40.103.0/24"]

  enable_nat_gateway = true
  single_nat_gateway = var.environment != "prod" # one NAT is cheaper; prod gets one per AZ

  public_subnet_tags  = { "kubernetes.io/role/elb" = 1 }
  private_subnet_tags = { "kubernetes.io/role/internal-elb" = 1 }
}

module "eks" {
  source  = "terraform-aws-modules/eks/aws"
  version = "~> 20.24"

  cluster_name                   = local.name
  cluster_version                = "1.31"
  cluster_endpoint_public_access = true
  vpc_id                         = module.vpc.vpc_id
  subnet_ids                     = module.vpc.private_subnets
  enable_cluster_creator_admin_permissions = true

  eks_managed_node_groups = {
    default = {
      instance_types = [var.node_instance_type]
      min_size       = 2
      max_size       = 6
      desired_size   = 2
    }
  }
}

resource "aws_security_group" "data" {
  name        = "${local.name}-data"
  description = "Postgres/Redis/Kafka reachable only from inside the VPC"
  vpc_id      = module.vpc.vpc_id

  ingress {
    from_port   = 0
    to_port     = 65535
    protocol    = "tcp"
    cidr_blocks = [module.vpc.vpc_cidr_block]
  }
  egress {
    from_port   = 0
    to_port     = 0
    protocol    = "-1"
    cidr_blocks = ["0.0.0.0/0"]
  }
}

resource "aws_db_subnet_group" "db" {
  name       = local.name
  subnet_ids = module.vpc.private_subnets
}

resource "aws_db_instance" "postgres" {
  identifier                   = local.name
  engine                       = "postgres"
  engine_version               = "16"
  instance_class               = var.db_instance_class
  allocated_storage            = 50
  max_allocated_storage        = 500
  storage_encrypted            = true
  db_name                      = "central_trading"
  username                     = "central"
  manage_master_user_password  = true # password lives in Secrets Manager, never in state files
  db_subnet_group_name         = aws_db_subnet_group.db.name
  vpc_security_group_ids       = [aws_security_group.data.id]
  multi_az                     = var.environment == "prod"
  backup_retention_period      = 14
  deletion_protection          = var.environment == "prod"
  skip_final_snapshot          = var.environment != "prod"
  performance_insights_enabled = true
}

resource "aws_elasticache_subnet_group" "redis" {
  name       = local.name
  subnet_ids = module.vpc.private_subnets
}

resource "aws_elasticache_replication_group" "redis" {
  replication_group_id       = local.name
  description                = "Cache and Redis Streams event bus"
  engine                     = "redis"
  engine_version             = "7.1"
  node_type                  = var.redis_node_type
  num_cache_clusters         = var.environment == "prod" ? 2 : 1
  automatic_failover_enabled = var.environment == "prod"
  subnet_group_name          = aws_elasticache_subnet_group.redis.name
  security_group_ids         = [aws_security_group.data.id]
  at_rest_encryption_enabled = true
  transit_encryption_enabled = true
}

resource "aws_msk_serverless_cluster" "kafka" {
  count        = var.enable_msk ? 1 : 0
  cluster_name = local.name
  vpc_config {
    subnet_ids         = module.vpc.private_subnets
    security_group_ids = [aws_security_group.data.id]
  }
  client_authentication {
    sasl { iam { enabled = true } }
  }
}

resource "aws_ecr_repository" "repo" {
  for_each             = toset(["central-trading-api", "central-trading-web"])
  name                 = each.key
  image_tag_mutability = "MUTABLE"
  image_scanning_configuration { scan_on_push = true }
}

# Application secrets (API keys, JWT secret, encryption key). Populate the
# value out-of-band (console/CLI) so secrets never touch Terraform state.
resource "aws_secretsmanager_secret" "app_env" {
  name = "${local.name}/app-env"
}
