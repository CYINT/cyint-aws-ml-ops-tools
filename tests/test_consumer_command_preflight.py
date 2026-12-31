"""Actual consumer typo must fail before any provider read or write."""
import pytest
from cyint_aws_ml_ops_tools.glue import jobs

@pytest.mark.parametrize("command", ["pyshell", "GLUEETL", "", None, {}, 42, "glueetl\n"])
def test_unsupported_command_rejected_before_provider_effects(mocker, command):
    glue, s3 = mocker.Mock(), mocker.Mock()
    glue.get_trigger.return_value = {"Trigger": {"Type": "ON_DEMAND", "State": "CREATED"}}
    credentials = mocker.patch.object(jobs, "resolve_aws_credentials")
    factory = mocker.patch.object(jobs.boto3, "client", side_effect=[glue, s3])
    with pytest.raises(ValueError, match="supported Glue job command"):
        jobs.define_job(name="consumer", command=command, file_location="script.py",
            destination_key="script.py", trigger_name="trigger", trigger_type="ON_DEMAND",
            aws_access_key="testing", aws_secret_key="testing", region="us-east-1",
            role="arn:aws:iam::123456789012:role/qualification",
            glue_script_bucket="scripts", environment_prefix="qualification-")
    credentials.assert_not_called()
    factory.assert_not_called()
    assert glue.mock_calls == []
    assert s3.mock_calls == []

@pytest.mark.parametrize("command", ["glueetl", "pythonshell", "gluestreaming", "glueray"])
def test_documented_command_names_preserved_in_pure_requests(command):
    create, update = jobs.prepare_job_requests("qualification-consumer", command,
        "s3://qualification-scripts/script.py",
        "arn:aws:iam::123456789012:role/qualification", "3", {})
    assert create["Command"]["Name"] == command
    assert update["JobUpdate"]["Command"]["Name"] == command


def test_direct_request_preflight_rejects_actual_consumer_typo_without_rewriting_it():
    with pytest.raises(ValueError, match="supported Glue job command"):
        jobs.prepare_job_requests("qualification-consumer", "pyshell",
            "s3://qualification-scripts/script.py",
            "arn:aws:iam::123456789012:role/qualification", "3", {})
