# Deployment: Errors After Release

## Symptoms
Error rate or latency rises within minutes of a deployment.

## Diagnosis
Compare error logs before and after the release. Check configuration changes, new environment variables, and database migrations.

## Mitigation
Send your findings to the on-call developer. If the release caused the problem, propose an action: abort the deployment if it is still running, or roll back to the previous version (revert to the old binaries) if it is done. The NOC can run the abort or rollback after consulting the on-call developer. If the release included a database migration, confirm with the owning team that the old version still works with the new schema.

## Escalation
Open an incident and notify the owning team immediately if customers are affected.
