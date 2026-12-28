# PostgreSQL: Too Many Connections

## Symptoms
Applications report "too many clients already" or time out while getting a connection from the pool. The DatabaseConnections metric is close to max_connections.

## Diagnosis
Query pg_stat_activity and group by state and application_name. Many sessions in "idle in transaction" usually point to application code that opens a transaction and never commits. A sudden rise after a deployment suggests a changed pool size.

## Mitigation
Collect your findings and send them to the on-call developer, who decides what to do. Do not terminate sessions or roll back without their approval.
If many sessions are "idle in transaction" for more than 10 minutes, the fix is to terminate them using pg_terminate_backend.
If a deployment changed the pool size, the fix is to roll it back.
Do not raise max_connections as a first step, because each connection consumes memory. Consult the on-call developer about its value.

## Escalation
Page the on-call developer if connections stay above 90% for 15 minutes.