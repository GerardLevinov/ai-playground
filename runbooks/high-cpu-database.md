# Database: High CPU

## Symptoms
CPUUtilization stays above 85% and query latency rises across several services.

## Diagnosis
Check the top queries by total execution time. Look for a new query, a missing index, or a batch job that started recently. Compare the start of the spike with the deployment history.

## Mitigation
Cancel a runaway query with pg_cancel_backend. Pause the batch job if it is the source. Adding an index requires approval from the owning team.

## Escalation
Page the database on-call if latency affects customers.
