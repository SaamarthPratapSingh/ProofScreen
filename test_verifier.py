from app.verifier import verify_quote

resume = "Built FastAPI microservices serving 4k req/s."

print("Real quote:", verify_quote("Built FastAPI microservices", resume))
print("Fake quote:", verify_quote("Led 12 Kubernetes engineers", resume))