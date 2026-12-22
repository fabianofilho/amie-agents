# CLAUDE.md, amie-agents

Sistema multi-agente médico (Dialogue, Mx e Safety) com Gemma 4, inspirado no AMIE do Google DeepMind. Dois caminhos de execução: (a) app_hf.py, Gradio com Google AI via GOOGLE_API_KEY, publicado como HF Space (remoto git hf); (b) amie.py + run_server.py, FastAPI + Streamlit com Ollama local (OLLAMA_MODEL). public/index.html é uma landing estática para Vercel.

## Estado e turno da noite
- Estado: ler TODO.md (EM PROGRESSO, depois PROXIMOS PASSOS NA ORDEM) e BACKLOG.md na raiz antes de agir. A /stop atualiza o TODO.md.
- Turno da noite (/night-review): branch noite/AAAA-MM-DD, relatório NOITE-AAAA-MM-DD.md na raiz, só commit local.
- Push de branch própria e PR em rascunho, quando o Fabiano pediu o trabalho: ok. Push na main, merge, deploy, publicação e envio externo: só com ok explícito dele (no turno da noite, nada disso).
- Segredo, .env e dado de paciente nunca entram em TODO, BACKLOG, CLAUDE.md ou relatório.

## Comandos
- HF Space local: `pip install -r requirements.txt && python app_hf.py` (Gradio; exige GOOGLE_API_KEY no ambiente).
- Modo Ollama: `python run_server.py` (FastAPI na porta 8000, local) e `streamlit run amie.py` (porta 8501). Usa as dependências de environment.yml, não as do requirements.txt.

## Estrutura
- app_hf.py: app Gradio do HF Space (app_file no frontmatter do README).
- amie.py, run_server.py: backend FastAPI e interface Streamlit via Ollama.
- public/index.html, vercel.json: landing estática (outputDirectory: public).
- requirements.txt (pilha Gradio/Google AI) e environment.yml (pilha FastAPI/Streamlit/Ollama): duas pilhas separadas.
- example.txt: exemplo sintético.

## Decisões
- GOOGLE_API_KEY só por variável de ambiente ou Secret do HF Space.
- Divergências conhecidas do README com o código: ver TODO.md, PROXIMOS PASSOS.
