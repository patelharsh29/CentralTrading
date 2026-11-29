variable "region" {
  type    = string
  default = "us-east-2"
}

variable "environment" {
  type        = string
  default     = "staging"
  description = "staging | prod"
}

variable "node_instance_type" {
  type    = string
  default = "t3.large"
}

variable "db_instance_class" {
  type    = string
  default = "db.t4g.medium"
}

variable "redis_node_type" {
  type    = string
  default = "cache.t4g.small"
}

variable "enable_msk" {
  type        = bool
  default     = false
  description = "Provision MSK Serverless (Kafka). Redis Streams is enough until event volume grows."
}
