# Sample Runs

```bash
# 1. Clear request (goes straight through without pausing)
talent-scout "Data Analyst, Bangalore" --save samples/clear_run

# 2. Ambiguous request (triggers the clarifying pause)
talent-scout "Engineer, Texas" --save samples/ambiguous_run
```

Each folder will contain:
- `brief.md`
- `brief.json`
- `clarifying_qa.json`
