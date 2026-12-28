# Server: Disk Almost Full

## Symptoms
Disk usage above 90%. Services fail to write logs or temporary files.

## Diagnosis
Use df -h to find the full volume and du -sh to find the largest directories. Common causes are logs without rotation and old Docker images.

## Mitigation
Compress or remove old logs after confirming the retention policy. Run docker image prune to remove unused images. Never delete database files by hand.

## Escalation
If the disk keeps filling after cleanup and shows no sign of going down, page the infrastructure on-call, even below 95%. Send them your findings.
