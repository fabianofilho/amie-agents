# TODO, amie-agents

Sistema multi-agente médico com Gemma 4 (HF Space em Gradio e modo local FastAPI/Streamlit com Ollama). Parado desde 2026-04-03; objetivo atual: alinhar documentação e dependências ao que realmente roda.

---

## STATUS ATUAL DO ROADMAP

### Concluido e deployado
- [x] **Migração para Gemma 4** (commit `b3e980c`)
- [x] **HF Space com UX voice-first** (commit `fede763`)
- [x] **Frontmatter HF Spaces e audioop-lts** (commit `3f99922`)
- [x] **Redesign da UI em duas colunas, identidade teal e barra de pipeline** (commit `a77a590`)
- [x] **Polimento de UI e labels do Gradio** (commits `d2cde09`, `c4e79bb`, `1520dd2`, `e33ab8c`)
- [x] **Landing estática para Vercel** (commits `17cd442`, `e2dda98`)

### EM PROGRESSO (parado aqui, para retomar)
- Nada em andamento registrado. Último commit: `e33ab8c` (2026-04-03). Não há PROGRESS.md nem ROADMAP para indicar trabalho parcial.

### PROXIMOS PASSOS NA ORDEM
- [ ] **Corrigir o README para refletir o app publicado**
  - Tabela Tecnologias (README.md:92-97) cita CrewAI, que não aparece no código nem em requirements.txt; falta Gradio/langchain-google-genai.
  - Por que primeiro: é só texto, sem risco, e o resto depende de saber qual pilha é a oficial.
- [ ] **Documentar app_hf.py em "Como Executar"** (README.md:146-155 cobre só run_server.py e amie.py)
- [ ] **Resolver a divergência requirements.txt x environment.yml**
  - requirements.txt é da pilha Gradio; environment.yml é da pilha FastAPI/Streamlit/Ollama. README.md:119-121 manda instalar requirements.txt para o caminho Ollama, que não instala fastapi, uvicorn, streamlit nem langchain-ollama.
- [ ] **Conferir imports de amie.py** (amie.py:4-5: langchain.chains.LLMChain e langchain.prompts) contra a versão instalada; não foi rodado.
- [ ] **Remover __pycache__ do versionamento e criar .gitignore** (pyc de amie versionados)
- [ ] **Documentar a relação entre o HF Space (remoto hf) e a landing do Vercel**

---

## INFRA
- Remotos: origin (GitHub) e hf (HF Space). Deploy real do app: HF Space.
- Landing estática: public/index.html com vercel.json.
- Variáveis: GOOGLE_API_KEY (HF Space/ambiente), OLLAMA_MODEL (modo local). Valores nunca em arquivos.

## HISTORICO
- 2026-04-03: último commit do projeto (`e33ab8c`, CSS do Gradio).
- 2026-12-13: TODO.md, BACKLOG.md e CLAUDE.md criados na organização dos projetos.
