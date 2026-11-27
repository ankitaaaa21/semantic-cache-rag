# Deployment Process

Production deployments run through the Jenkins pipeline after the main branch is green. Deployments use a canary strategy: 5% of traffic for 15 minutes, then 50% for 15 minutes, then 100%.

A deployment is rolled back automatically if the error rate rises more than 2 percentage points above the baseline during a canary stage.

Deployments are frozen from 16:00 on Friday until Monday 09:00, and during the company shutdown between December 24 and January 1. Emergency fixes during a freeze need approval from the on-call Engineering Director.
