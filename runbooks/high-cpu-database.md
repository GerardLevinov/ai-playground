# Database: High CPU

## Symptoms
CPUUtilization stays above 85% and query latency rises across several services.

## Diagnosis
Check whether an unusual query was running at the time of the CPU alert. Check the top queries by total execution time. Look for a new query, a missing index, or a batch job that started recently. Compare the start of the spike with the deployment history.

## Mitigation
Send your findings to the on-call developer, who decides what to do. Do not cancel a query without their approval. After approval, cancel a runaway query with pg_cancel_backend, or pause the batch job if it is the source. Adding an index requires approval from the owning team.

## Escalation
Wait 5 minutes (one monitor update) to see whether CPU goes down, and investigate the cause meanwhile. If it does not go down, page the database's on-call developer with your findings. Page immediately if latency affects customers.
