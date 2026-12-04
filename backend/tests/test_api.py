def test_health(client_with):
    r = client_with([]).get("/health")
    assert r.status_code == 200 and r.json()["documents"] == ["auto", "habitation"]


def test_ask_returns_answer_and_sources(client_with):
    r = client_with(["Franchise de 300 € [1]."]).post("/ask", json={"question": "franchise vol ?"})
    body = r.json()
    assert r.status_code == 200 and body["answer"].startswith("Franchise")
    assert len(body["sources"]) > 0 and "citation" in body["sources"][0]


def test_agent_endpoint(client_with):
    r = client_with(["Réponse directe."]).post("/agent", json={"question": "Bonjour, qui es-tu ?"})
    assert r.status_code == 200 and r.json()["steps"] == []


def test_input_validation(client_with):
    c = client_with([])
    assert c.post("/ask", json={"question": "x"}).status_code == 422
    assert c.post("/ask", json={"question": "valide", "contract": "vie"}).status_code == 422
