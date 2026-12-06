variable "project_id" {
  type    = string
  default = "forseti-505116"
}

variable "region" {
  type    = string
  default = "europe-west4"
}

variable "owner_email" {
  type      = string
  sensitive = true
}

variable "daily_llm_cost_threshold_usd" {
  description = "Alert when the sum of daily recommendation model costs exceeds this USD amount."
  type        = number
  default     = 5

  validation {
    condition     = var.daily_llm_cost_threshold_usd >= 0
    error_message = "daily_llm_cost_threshold_usd must be non-negative."
  }
}

variable "credentials_version" {
  description = "Bump to rotate the database passwords; all write-only credentials rotate together."
  type        = number
  default     = 1
}

variable "housekeeping_bootstrap_image" {
  description = "Placeholder image for the first creation of the housekeeping job; CD replaces it with the API image."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/job:latest"
}

variable "api_bootstrap_image" {
  description = "Placeholder image for the first creation of the API service; CD owns the deployed image."
  type        = string
  default     = "us-docker.pkg.dev/cloudrun/container/hello"
}

variable "agent_modes" {
  description = "Runtime agent modes; set any mode to off as an emergency kill switch."
  type        = map(string)
  default = {
    FUNDAMENTAL_AGENT_MODE = "enforced"
    TECHNICAL_AGENT_MODE   = "enforced"
    CRITIC_MODE            = "enforced"
  }
  validation {
    condition = (
      toset(keys(var.agent_modes)) == toset([
        "FUNDAMENTAL_AGENT_MODE",
        "TECHNICAL_AGENT_MODE",
        "CRITIC_MODE",
      ]) &&
      alltrue([for mode in values(var.agent_modes) : contains(["off", "shadow", "enforced"], mode)])
    )
    error_message = "agent_modes must set the fundamental, technical and critic modes to off, shadow or enforced."
  }
}

variable "gemini_model" {
  description = "Gemini model used by the API agents."
  type        = string
  default     = "gemini-2.5-flash-lite"
}

variable "embedding_model" {
  description = "Vertex embedding model used by the API."
  type        = string
  default     = "text-embedding-004"
}

variable "edgar_user_agent" {
  description = "SEC EDGAR user-agent value used for filing requests."
  type        = string
  default     = "Forseti/0.1 (gazer-flair9o@icloud.com)"
}

variable "gemini_enterprise_enabled" {
  description = "Whether to provision Discovery Engine / Gemini Enterprise workload resources."
  type        = bool
  default     = false
}

variable "gemini_enterprise_location" {
  description = "Discovery Engine multi-region location (eu, us, or global)."
  type        = string
  default     = "eu"

  validation {
    condition     = contains(["global", "us", "eu"], var.gemini_enterprise_location)
    error_message = "gemini_enterprise_location must be one of global, us, or eu."
  }
}

variable "gemini_enterprise_engine_id" {
  description = "Discovery Engine search engine identifier for Gemini Enterprise."
  type        = string
  default     = "forseti-enterprise"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,61}[a-z0-9]$", var.gemini_enterprise_engine_id))
    error_message = "gemini_enterprise_engine_id must be 4-63 lowercase alphanumeric or hyphen characters starting with a letter and ending with an alphanumeric character."
  }
}

variable "gemini_enterprise_display_name" {
  description = "Display name for the Gemini Enterprise engine and placeholder context."
  type        = string
  default     = "Forseti Equity Research"
}

variable "gemini_enterprise_authorized_group" {
  description = "Optional dedicated Google group email granted Gemini Enterprise access."
  type        = string
  default     = ""

  validation {
    condition = (
      var.gemini_enterprise_authorized_group == "" ||
      can(regex("^[^@\\s]+@[^@\\s]+\\.[^@\\s]+$", var.gemini_enterprise_authorized_group))
    )
    error_message = "gemini_enterprise_authorized_group must be empty or a valid group email address, never a public principal."
  }
}

variable "agent_engine_resource_name" {
  description = "Optional Vertex AI Agent Engine Reasoning Engine resource name to grant Discovery Engine invocation access."
  type        = string
  default     = ""

  validation {
    condition = (
      var.agent_engine_resource_name == "" ||
      can(regex("^projects/[a-z0-9-]+/locations/europe-west4/reasoningEngines/[A-Za-z0-9._-]+$", var.agent_engine_resource_name))
    )
    error_message = "agent_engine_resource_name must be empty or match projects/<project>/locations/europe-west4/reasoningEngines/<id>."
  }
}
