# Workflow Diagram

```mermaid
flowchart TD
    A[User Request] --> B[Understand Request]
    B --> C[Classifier Node]
    C --> D[Planner Node]
    D --> E[Tool Decision Node]
    E -->|Needs tool| F[Tool Execution Node]
    E -->|No tool| G[Response Generation Node]
    F --> G
    G --> H[Validation Node]
    H -->|Pass| I[Risk Check Node]
    H -->|Fail and retries left| G
    H -->|Fail and no retries left| K[Human Review Routing]
    I -->|Low risk and high confidence| J[Final Response]
    I -->|High risk or low confidence| K
    K --> J
```

This diagram matches the assignment brief and shows the full control flow from input to final output or escalation.
