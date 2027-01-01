"""Public entrypoint must reject known-invalid intent/state before all writes."""
from copy import deepcopy

import boto3
from botocore.exceptions import ClientError, ParamValidationError
from botocore.stub import Stubber, ANY
import pytest

from cyint_aws_ml_ops_tools.glue import jobs


def arguments(**overrides):
    values = dict(name="job", command="glueetl", file_location="script.py", destination_key="script.py",
                  trigger_name="trigger", trigger_type="ON_DEMAND", aws_access_key="testing",
                  aws_secret_key="testing", region="us-east-1", role="qualification",
                  glue_script_bucket="scripts", environment_prefix="qualification-", job_configuration={})
    return {**values, **overrides}


def clients(mocker):
    glue, s3 = mocker.Mock(), mocker.Mock()
    glue.get_trigger.return_value = {"Trigger": {"Type": "ON_DEMAND", "State": "CREATED"}}
    mocker.patch.object(jobs.boto3, "client", side_effect=[glue, s3])
    return glue, s3


def assert_no_writes(glue, s3):
    assert s3.mock_calls == []
    for method in ("create_job", "update_job", "create_trigger", "update_trigger"):
        getattr(glue, method).assert_not_called()


def test_public_trigger_conflict_stops_before_bucket_script_and_job_writes(mocker):
    glue, s3 = clients(mocker)
    glue.get_trigger.return_value = {"Trigger": {"Type": "SCHEDULED", "State": "CREATED"}}
    with pytest.raises(ValueError, match="explicit migration"):
        jobs.define_job(**arguments())
    glue.get_trigger.assert_called_once_with(Name="qualification-trigger")
    assert_no_writes(glue, s3)


@pytest.mark.parametrize("code", ["AccessDeniedException", "ThrottlingException", "ValidationException"])
def test_public_trigger_read_failure_stops_before_any_write(mocker, code):
    glue, s3 = clients(mocker)
    glue.get_trigger.side_effect = ClientError({"Error": {"Code": code}}, "GetTrigger")
    with pytest.raises(ClientError):
        jobs.define_job(**arguments())
    assert_no_writes(glue, s3)


@pytest.mark.parametrize("code", ["AccessDeniedException", "ThrottlingException"])
def test_public_job_read_failure_stops_before_any_write(mocker, code):
    glue, s3 = clients(mocker)
    glue.get_job.side_effect = ClientError({"Error": {"Code": code}}, "GetJob")
    with pytest.raises(ClientError):
        jobs.define_job(**arguments())
    glue.get_trigger.assert_not_called()
    assert_no_writes(glue, s3)


@pytest.mark.parametrize("kind,definition", [
    ("SCHEDULED", {"Schedule": 42}),
    ("CONDITIONAL", {"Predicate": {"Conditions": "invalid"}}),
    ("EVENT", {"EventBatchingCondition": {"BatchSize": "two"}}),
    ("ON_DEMAND", {"Actions": [{"JobName": 42}]}),
])
def test_real_sdk_trigger_shape_rejected_before_any_provider_lookup_or_write(mocker, kind, definition):
    glue, s3 = clients(mocker)
    with pytest.raises(ParamValidationError):
        jobs.define_job(**arguments(trigger_type=kind, trigger_definition=definition))
    assert glue.mock_calls == []
    assert s3.mock_calls == []


@pytest.mark.parametrize("configuration", [
    {"MaxRetries": "invalid"}, {"DefaultArguments": {"--name": 42}}, {"UnsupportedField": True},
])
def test_real_sdk_job_shape_rejected_before_any_provider_lookup_or_write(mocker, configuration):
    glue, s3 = clients(mocker)
    original = deepcopy(configuration)
    with pytest.raises(ParamValidationError):
        jobs.define_job(**arguments(job_configuration=configuration))
    assert glue.mock_calls == []
    assert s3.mock_calls == []
    assert configuration == original


def test_real_sdk_full_public_sequence_reads_before_writes_and_preserves_configuration(mocker, tmp_path):
    source = tmp_path / "script.py"
    source.write_bytes(b"pass")
    mocker.patch.object(jobs, "uuid4").return_value.hex = "a" * 32
    key = "a" * 32 + "-script.py"
    glue = boto3.client("glue", region_name="us-east-1")
    s3 = boto3.client("s3", region_name="us-east-1")
    order = []
    glue.meta.events.register("before-parameter-build.*.*", lambda model, **kw: order.append(model.name))
    s3.meta.events.register("before-parameter-build.*.*", lambda model, **kw: order.append(model.name))
    mocker.patch.object(jobs.boto3, "client", side_effect=[glue, s3])
    configuration = {"DefaultArguments": {"--qualification": "true"}, "MaxRetries": 1,
                     "Role": "intended-role", "SecurityConfiguration": "intended-security"}
    original = deepcopy(configuration)
    command = {"Name": "glueetl", "ScriptLocation": "s3://qualification-scripts/" + key, "PythonVersion": "3"}
    action = [{"JobName": "qualification-job"}]
    with Stubber(glue) as g, Stubber(s3) as storage:
        g.add_client_error("get_job", "EntityNotFoundException", expected_params={"JobName": "qualification-job"})
        g.add_client_error("get_trigger", "EntityNotFoundException", expected_params={"Name": "qualification-trigger"})
        storage.add_response("list_buckets", {"Buckets": [{"Name": "qualification-scripts"}]}, {"Prefix": "qualification-scripts", "BucketRegion": "us-east-1"})
        storage.add_response("put_object", {}, {"Bucket": "qualification-scripts", "Key": key, "IfNoneMatch": "*", "Body": ANY})
        g.add_response("create_job", {"Name": "qualification-job"}, {"Name": "qualification-job", **original, "Command": command})
        g.add_response("create_trigger", {}, {"Name": "qualification-trigger", "Type": "ON_DEMAND", "Actions": action})
        g.add_response("update_trigger", {}, {"Name": "qualification-trigger", "TriggerUpdate": {"Actions": action}})
        result = jobs.define_job(**arguments(file_location=source, job_configuration=configuration))
        g.assert_no_pending_responses()
        storage.assert_no_pending_responses()
    assert order == ["GetJob", "GetTrigger", "ListBuckets", "PutObject", "CreateJob", "CreateTrigger", "UpdateTrigger"]
    assert result["job"] == {"JobName": "qualification-job"} and result["trigger"] == {}
    assert configuration == original


def test_create_denied_never_exposes_a_partial_job_or_updates_triggers(mocker, tmp_path):
    glue, s3 = clients(mocker)
    glue.get_job.side_effect = ClientError({"Error": {"Code": "EntityNotFoundException"}}, "GetJob")
    glue.create_job.side_effect = ClientError({"Error": {"Code": "AccessDeniedException"}}, "CreateJob")
    s3.meta.region_name = "us-east-1"
    s3.list_buckets.return_value = {"Buckets": [{"Name": "qualification-scripts"}]}
    source = tmp_path / "script.py"
    source.write_bytes(b"pass")
    config = {"Role": "restricted-role", "SecurityConfiguration": "required", "MaxRetries": 0}
    with pytest.raises(ClientError, match="AccessDeniedException"):
        jobs.define_job(**arguments(file_location=source, job_configuration=config))
    assert glue.create_job.call_count == 1
    request = glue.create_job.call_args.kwargs
    assert request == {"Name": "qualification-job", **config, "Command": {
        "Name": "glueetl", "PythonVersion": "3",
        "ScriptLocation": "s3://qualification-scripts/" + s3.put_object.call_args.kwargs["Key"],
    }}
    glue.update_job.assert_not_called()
    glue.create_trigger.assert_not_called()
    glue.update_trigger.assert_not_called()


def test_update_denied_leaves_running_script_and_trigger_untouched(mocker, tmp_path):
    glue, s3 = clients(mocker)
    s3.meta.region_name = "us-east-1"
    s3.list_buckets.return_value = {"Buckets": [{"Name": "qualification-scripts"}]}
    jobs.boto3.client.side_effect = [glue, s3, glue, s3]
    original = {"Command": {"ScriptLocation": "s3://qualification-scripts/script.py"}, "Role": "old-role"}
    glue.get_job.return_value = {"Job": deepcopy(original)}
    objects = {"script.py": b"old"}
    source = tmp_path / "script.py"
    source.write_bytes(b"replacement")

    def put(*, Bucket, Key, Body, IfNoneMatch):
        assert Bucket == "qualification-scripts" and IfNoneMatch == "*"
        assert Key not in objects
        objects[Key] = Body.read()

    s3.put_object.side_effect = put
    glue.update_job.side_effect = ClientError({"Error": {"Code": "AccessDeniedException"}}, "UpdateJob")
    for _ in range(2):
        with pytest.raises(ClientError, match="AccessDeniedException"):
            jobs.define_job(**arguments(file_location=source))
        update = glue.update_job.call_args.kwargs["JobUpdate"]
        key = update["Command"]["ScriptLocation"].removeprefix("s3://qualification-scripts/")
        assert key != "script.py" and objects[key] == b"replacement"
        assert objects["script.py"] == b"old"
        assert glue.get_job.return_value["Job"] == original
    assert len(objects) == 3
    s3.upload_file.assert_not_called()
    s3.create_bucket.assert_not_called()
    glue.create_job.assert_not_called()
    glue.create_trigger.assert_not_called()
    glue.update_trigger.assert_not_called()


@pytest.mark.parametrize("code", ["PreconditionFailed", "ConditionalRequestConflict", "AccessDenied"])
def test_script_write_errors_do_not_change_jobs_or_triggers(mocker, tmp_path, code):
    glue, s3 = clients(mocker)
    source = tmp_path / "script.py"
    source.write_bytes(b"replacement")
    s3.meta.region_name = "us-east-1"
    s3.list_buckets.side_effect = [
        {"Buckets": [{"Name": "qualification-scripts-other"}], "ContinuationToken": "next"},
        {"Buckets": [{"Name": "qualification-scripts"}]},
    ]
    s3.put_object.side_effect = ClientError({"Error": {"Code": code}}, "PutObject")
    with pytest.raises(ClientError, match=code):
        jobs.define_job(**arguments(file_location=source))
    assert s3.list_buckets.call_args.kwargs["ContinuationToken"] == "next"
    assert s3.put_object.call_count == 1
    assert s3.put_object.call_args.kwargs["IfNoneMatch"] == "*"
    s3.create_bucket.assert_not_called()
    s3.upload_file.assert_not_called()
    for method in ("create_job", "update_job", "create_trigger", "update_trigger"):
        getattr(glue, method).assert_not_called()


@pytest.mark.parametrize("denied", [False, True])
def test_east_bucket_must_be_owned_before_writes(mocker, denied):
    glue, s3 = clients(mocker)
    s3.meta.region_name = "us-east-1"
    if denied:
        s3.list_buckets.side_effect = ClientError({"Error": {"Code": "AccessDenied"}}, "ListBuckets")
    else:
        s3.list_buckets.return_value = {"Buckets": [{"Name": "qualification-scripts-other"}]}
    with pytest.raises(ClientError if denied else ValueError):
        jobs.define_job(**arguments())
    s3.create_bucket.assert_not_called()
    s3.put_object.assert_not_called()
    glue.update_job.assert_not_called()


def test_repeated_listing_token_stops_before_any_write(mocker):
    glue, s3 = clients(mocker)
    s3.meta.region_name = "us-east-1"
    s3.list_buckets.return_value = {"Buckets": [], "ContinuationToken": "repeated"}
    with pytest.raises(ValueError, match="continuation token"):
        jobs.define_job(**arguments())
    assert s3.list_buckets.call_count == 2
    s3.create_bucket.assert_not_called()
    s3.put_object.assert_not_called()
    glue.update_job.assert_not_called()
