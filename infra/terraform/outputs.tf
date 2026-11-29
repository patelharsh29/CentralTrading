output "eks_cluster_name" { value = module.eks.cluster_name }
output "postgres_endpoint" { value = aws_db_instance.postgres.endpoint }
output "postgres_secret_arn" { value = aws_db_instance.postgres.master_user_secret[0].secret_arn }
output "redis_endpoint" { value = aws_elasticache_replication_group.redis.primary_endpoint_address }
output "kafka_cluster_arn" { value = var.enable_msk ? aws_msk_serverless_cluster.kafka[0].arn : null }
output "ecr_repositories" { value = { for k, r in aws_ecr_repository.repo : k => r.repository_url } }
output "app_env_secret_arn" { value = aws_secretsmanager_secret.app_env.arn }
