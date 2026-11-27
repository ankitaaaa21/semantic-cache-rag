# Code Review Guidelines

Every pull request needs at least 1 approval from someone other than the author before it can be merged. Changes to authentication, billing or infrastructure code need 2 approvals, including one from the owning team.

The target time for a first review response is 4 business hours. Pull requests with more than 400 changed lines should be split into smaller ones.

Tests are required for any change to business logic. Dependabot pull requests that only bump a patch version may be merged without human review if CI is green; minor and major version bumps need a normal review.
