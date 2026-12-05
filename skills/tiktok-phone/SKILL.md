---
name: tiktok-phone
description: Sessões autônomas de navegação no TikTok pelo Espelhamento do iPhone (iPhone Mirroring) para treinar o algoritmo de uma conta num nicho — assiste até o fim o que é do nicho, pula o resto na hora e detecta o fim real de cada vídeo. Use quando o usuário pedir para aquecer/treinar a conta no TikTok pelo iPhone, rodar a sessão de navegação, ou disser algo como "roda 30 min no TikTok da @conta".
---

# tiktok-phone — orquestração pelo Claude Code

O motor `tiktok-phone` decide tudo sozinho, localmente, em tempo real (captura de tela
contínua, OCR, MobileCLIP no Neural Engine, leitura da barra de progresso, gestos).
**Você não analisa frames nem decide vídeo a vídeo.** Seu papel: configurar, iniciar,
acompanhar eventos de alto nível, parar e resumir.

## 1. Coletar a configuração (uma rodada de perguntas)
Conta (@), nicho (1 frase), conteúdos para assistir, conteúdos para pular, duração (min).
Se já existir `profiles/<conta>.yaml`, ofereça reutilizar.

## 2. Escrever o perfil `profiles/<conta>.yaml`
Use `profiles/fitness.yaml` como modelo. Regras:
- `keywords` / `hashtags` (sem #) / `creators`: termos que aparecem NA TELA (legenda, texto sobreposto), em português e inglês.
- `clip_prompts`: 5–8 frases curtas **em inglês** descrevendo a CENA visual
  ("a person lifting weights at the gym"). Faça o mesmo em `exclude.clip_prompts`
  com o que deve ser pulado (inclua genéricos: "an advertisement for a product",
  "a person dancing", "people talking at home").
- `policy.threshold` 0.55 por padrão; suba para ser mais exigente.
- Vídeos com menos de 500 curtidas são pulados mesmo sendo do nicho (`policy.min_likes`; 0 desliga).
- Curtidas: `likes` curte só vídeos do nicho com 5 mil+ curtidas, ~1 a cada 15 vídeos com intervalo aleatório (evento `video.liked`). Desligue com `likes: {enabled: false}`.
- Carrosséis/posts de foto são sempre pulados (`policy.carousel: skip`). O swipe espera um tempo humano (`engine.human_delay`, ~1,6 s para pular, ~0,7 s após o fim); desligue com `human_delay: false` só se o usuário pedir velocidade máxima.

## 3. Checar e iniciar
```bash
tiktok-phone doctor                      # tudo OK? (Espelhamento aberto, TikTok em "Para você")
tiktok-phone models fetch                # só na primeira vez (~190 MB)
tiktok-phone start -p profiles/<conta>.yaml -d <minutos>
```
O iPhone deve estar bloqueado e perto do Mac. O cursor do Mac fica ocupado durante a sessão — avise o usuário.

## 4. Acompanhar (sem ler cada vídeo)
Use a ferramenta Monitor (ou Bash em background) em:
```bash
tiktok-phone events -f -t session,alert,stats --compact
```
- `stats` a cada 30 s: vídeos, assistidos, pulados, latências.
- `alert`: `gesture_failed`, `maybe_paused`, `classifier_error` → informe o usuário.
- `session.paused` (espelhamento interrompido): peça para bloquear o iPhone; o motor retoma sozinho.
- `session.stopped`: fim.

`tiktok-phone status` mostra o estado a qualquer momento; `tiktok-phone stop` encerra.

## 5. Resumir
```bash
tiktok-phone bench   # relatório da última sessão
```
Resuma: duração, vídeos vistos, % assistidos, como os vídeos terminaram, alertas.
Se quase tudo foi pulado ou assistido, sugira ajustar `clip_prompts` / `threshold`.
