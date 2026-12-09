# Deployment: Errors After Release

## Symptoms
Error rate or latency rises within minutes of a deployment.

## Diagnosis
Compare error logs before and after the release. Check configuration changes, new environment variables, and database migrations.

## Mitigation
Roll back to the previous version. If the release included a database migration, confirm with the owning team that the old version still works with the new schema.

## Escalation
Open an incident and notify the owning team immediately if customers are affected.
