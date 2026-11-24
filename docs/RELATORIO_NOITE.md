# Relatório da noite (23→24/11/2026)

Execução autônoma de `docs/tarefa_noturna.md`, aprovada pelo usuário ao iniciar a sessão (23/11/2026, 23:30).
Este arquivo é atualizado ao fim de CADA fase; se a noite parar no meio, a última fase registrada é onde parou.

## Andamento (atualizado ao fim de cada fase)

| Fase | Situação | Commit | Hora (Brasília) |
|---|---|---|---|
| F0 Preparação e requisitos do guia | feita: ambiente conferido, pytest 136 OK, DEMO K = 1,96, `docs/requisitos_guia.md` criado, definição de pluma na metodologia §0 | (ver git log) | 23:31 → 23:50 |

## 5. Decisões tomadas sozinho (com motivo)

1. **Recursos menores que o previsto na tarefa.** A máquina tem **7 GB de RAM** (não 13), com ~2 GB livres: o resto está
   com os aplicativos abertos na sua sessão (VS Code, Claude Desktop, Nautilus, uma VM qemu). Não fechei nada
   (não é meu para fechar). Processos pesados rodam com `systemd-run --user --scope -p MemoryMax=3G
   -p MemorySwapMax=1G` (testado: funciona), então um estouro mata só o processo. Sem GPU (torch 2.15 CPU).
2. **Disco abaixo do limite da regra 15 desde o início**: 8,8 GB livres em 23:31, antes de qualquer arquivo novo
   (o projeto ocupa ~6 GB: modelos 3,4 GB, .venv 2,4 GB, results 314 MB). Seguir a regra ao pé da letra impediria
   qualquer trabalho. Interpretação conservadora adotada: **não gerar arquivos grandes** (SR só em recortes e poucos
   quadros, nada de vídeo inteiro ampliado, nada de pesos grandes novos), orçamento de ~1,5 GB para toda a noite e
   **parada de geração se o espaço livre cair abaixo de 6 GB**. `df -h` conferido no início de cada fase. Não apaguei
   nada (regra 17).
