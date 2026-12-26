"""Optional verification for an explicitly identified legacy SageMaker run.

This module never launches a job, uploads data, or unpickles a model.
"""
from hashlib import sha256
from urllib.parse import urlsplit


def verify_run(client, manifest, feature_names, labels, archive):
    """Check the exact job and locally held bytes against a trusted training manifest."""
    if not feature_names or len(feature_names) != len(set(feature_names)):
        raise ValueError("Empty or duplicate feature names")
    if manifest["class_map"] != {"no_further_action":0,"other_known":1}:
        raise ValueError("Unexpected training labels")
    if labels != manifest["class_map"] or list(feature_names)!=manifest["features"]:
        raise ValueError("Feature order or class mapping differs from training")
    job = client.describe_training_job(TrainingJobName=manifest["job_name"])
    if (job["TrainingJobName"]!=manifest["job_name"] or job["TrainingJobStatus"]!="Completed"
        or job["TrainingJobArn"]!=manifest["job_arn"]):
        raise ValueError("Unexpected or incomplete training job")
    uri = job["ModelArtifacts"]["S3ModelArtifacts"]
    if urlsplit(uri).scheme!="s3" or uri!=manifest["artifact_uri"]:
        raise ValueError("Unexpected artifact")
    if sha256(archive.read_bytes()).hexdigest()!=manifest["sha256"]:
        raise ValueError("Artifact checksum differs from training")
    return uri

