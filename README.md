# EdgeVision AI — People Analytics & Visão Computacional Local

Contagem e rastreamento inteligente de pessoas em vídeos e **Câmeras IP ao vivo** utilizando **YOLO11** e **ByteTrack**. Sem necessidade de treinamento, anotação ou envio de dados para a nuvem — clone, execute e apresente.

O sistema gera **contagem bidirecional (Entradas / Saídas)** através de uma linha virtual interativa, calcula o **tempo de permanência (*dwell time*)** em zonas poligonais de interesse e renderiza um **mapa de calor de tráfego (*footfall heatmap*)** dos passos dos pedestres.

```
┌──────────────────┐   ┌─────────────────┐   ┌──────────────┐   ┌──────────────────────────┐
│ Vídeo Local /    │──▶│ Detector YOLO11 │──▶│  ByteTrack   │──▶│ Linha In/Out · Zonas     │──▶ MP4 (H.264) + Heatmap
│ Câmera IP (RTSP) │   │ (Classe pessoa) │   │ (IDs únicos) │   │ Heatmap · CSVs Timeline  │    + Dashboard em Tempo Real
└──────────────────┘   └─────────────────┘   └──────────────┘   └──────────────────────────┘
```

---

## Destaques da Solução

- **Zero Treinamento Prévio:** Utiliza pesos pré-treinados do YOLO11 da Ultralytics na classe `person` do COCO dataset.
- **Linha Virtual Desenhável no Próprio Vídeo:** A interface web carrega o primeiro quadro e permite arrastar a linha vetorial diretamente com o mouse, sem adivinhar coordenadas.
- **Detecção com Sentido Direcional:** Uma seta vetorial no visor indica a direção de **Entrada**, podendo ser invertida com um clique.
- **Medição Precisa nos Pés (*Bottom-Center*):** Ao contrário de abordagens que usam o centro da caixa (que geram falsas contagens quando a cabeça cruza a linha antes dos pés), o EdgeVision AI calcula o cruzamento exatamente no ponto de contato dos pés com o solo.
- **Zonas com Tempo de Permanência:** Desenhe polígonos na tela para auditar o fluxo: visitantes totais, pico de ocupação simultânea e tempo mediano/médio/máximo de permanência.
- **Mapa de Calor de Passadas (*Footfall Heatmap*):** Acumula o rastro dos passos ao longo do tempo, gerando um mapa térmico colorido sobreposto à cena com escala graduada.
- **Câmeras IP e Streams ao Vivo:** Suporte nativo a streams RTSP (Intelbras, Hikvision, Dahua), streams HTTP/HLS (`.m3u8`) e Webcams locais conectadas por USB (`0`).
- **Visualização em Tempo Real (Live Stream):** Durante o processamento, o dashboard renderiza o vídeo frame a frame com caixas, IDs e contadores dinâmicos.
- **Privacidade & Edge AI (100% Local):** Nenhum frame de vídeo ou dado biométrico é transmitido para servidores externos (total conformidade com a LGPD).
- **Exportação Completa de Indicadores:** Download do vídeo processado em H.264, mapa de calor em alta resolução e planilhas CSV com a série temporal de ocupação.

---

## Demonstração Visual

| Rastreamento e Linha Virtual | Mapa de Calor de Tráfego (*Heatmap*) |
|---|---|
| ![Rastreamento de pessoas com linha e zonas](docs/demo_counting.jpg) | ![Mapa de calor de fluxo de pedestres](docs/demo_heatmap.jpg) |
| *Caixas delimitadoras com IDs persistentes, pontos de contato nos pés e rastro. Linha azul registrando entradas/saídas e zona poligonal auditando ocupação.* | *Densidade acumulada das passadas sobreposta ao frame estático. As áreas quentes revelam as rotas preferenciais de caminhada.* |

---

## Início Rápido no Windows

### Opção 1: Inicialização com 1 Clique (Recomendado)

Dê um duplo clique no arquivo [`iniciar_dashboard.bat`](file:///c:/Users/johnb/Documents/GitHub/people-counting/iniciar_dashboard.bat) na raiz do projeto. O script inicializará o servidor local com recarregamento automático e abrirá o navegador em:

* **Dashboard Web:** [http://127.0.0.1:8000](http://127.0.0.1:8000)
* **Documentação Swagger (API REST):** [http://127.0.0.1:8000/api/docs](http://127.0.0.1:8000/api/docs)

---

### Opção 2: Manual via Terminal (PowerShell)

Requisitos: Python 3.10 ou 3.11.

```powershell
# 1. Ativar o ambiente virtual
.\.venv\Scripts\Activate.ps1

# 2. Instalar dependências (caso seja a primeira execução)
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt imageio-ffmpeg

# 3. Baixar os vídeos de demonstração (opcional)
python scripts/download_samples.py

# 4. Iniciar o servidor FastAPI com recarregamento automático
uvicorn webapp:app --host 127.0.0.1 --port 8000 --app-dir src --reload
```

---

### Opção 3: Via Docker / Docker Compose

Se preferir rodar isolado em container Docker:

```bash
# Execução na CPU
docker compose up web

# Execução com aceleração GPU NVIDIA CUDA
docker compose --profile gpu up web-gpu
```

---

## Conexão com Câmeras IP e Streams ao Vivo

O sistema suporta qualquer fonte de vídeo suportada pelo OpenCV/FFmpeg. Na aba **Câmera IP / Ao Vivo** do dashboard, selecione um dos atalhos pré-configurados ou informe a URL do seu dispositivo:

### Exemplos de URLs de Conexão:

| Tipo de Câmera | Formato da URL | Exemplo Prático |
|---|---|---|
| **Webcam USB / Integrada** | Índice numérico do dispositivo | `0` ou `1` |
| **Intelbras / Dahua (RTSP)** | `rtsp://<user>:<pass>@<IP>:554/cam/realmonitor?channel=1&subtype=0` | `rtsp://admin:admin123@192.168.1.108:554/cam/realmonitor?channel=1&subtype=0` |
| **Hikvision (RTSP)** | `rtsp://<user>:<pass>@<IP>:554/Streaming/Channels/101` | `rtsp://admin:12345@192.168.1.64:554/Streaming/Channels/101` |
| **Celular Android (IP Webcam)** | `http://<IP>:<porta>/video` | `http://192.168.1.15:8080/video` |
| **Stream Público na Web (HLS)** | URL com terminação `.m3u8` | `https://test-streams.mux.dev/x36xhzz/x36xhzz.m3u8` |

> **Dica de Operação:** Ao analisar uma câmera IP contínua, você pode definir um tempo limite no painel (ex: 60 segundos) ou deixar o processamento rodando indefinidamente e clicar em **Interromper Processamento** quando quiser consolidar os números.

---

## Execução via Linha de Comando (CLI)

Você também pode processar vídeos diretamente via terminal com o script `track.py`:

```powershell
# Execução básica na CPU com gravação de vídeo e heatmap
python src/track.py --source data/crowd_street.mp4 --output output/resultado.mp4 --heatmap output/heatmap.jpg

# Definindo linha personalizada e invertendo sentido
python src/track.py --source data/crowd_street.mp4 --line 0.10,0.60,0.90,0.60 --flip

# Monitorando uma zona de permanência (dwell time)
python src/track.py --source data/crowd_street.mp4 --zone "parada:0.25,0.40 0.75,0.40 0.85,0.95 0.15,0.95" --timeline output/ocupacao.csv

# Processando câmera IP com visualização em janela OpenCV (pressione 'q' para sair)
python src/track.py --source rtsp://admin:senha@192.168.1.100:554/stream --show
```

### Principais Parâmetros da CLI:

| Parâmetro | Padrão | Descrição |
|---|---|---|
| `--source` | `data/crowd_street.mp4` | Caminho do arquivo, URL RTSP/HTTP ou índice de webcam (`0`). |
| `--output` | `output/counted.mp4` | Destino do vídeo anotado. Use `none` para desativar a gravação. |
| `--model` | `yolo11n.pt` | Modelo YOLO da Ultralytics (`yolo11n.pt`, `yolo11s.pt`, etc.). |
| `--tracker` | `bytetrack.yaml` | Algoritmo de rastreamento (`bytetrack.yaml` ou `botsort.yaml`). |
| `--conf` | `0.3` | Limiar mínimo de confiança da detecção de pessoas (0.0 a 1.0). |
| `--imgsz` | `640` | Resolução interna de inferência (320, 640, 1280 para pessoas distantes). |
| `--device` | `auto` | Dispositivo de processamento: `cpu` ou `0` (GPU NVIDIA). |
| `--line` | `0.05,0.65,0.95,0.65` | Coordenadas da linha normalizadas `x1,y1,x2,y2` (0.0 a 1.0). |
| `--flip` | desativado | Inverte qual lado da linha computa como Entrada (`in`). |
| `--zone` | — | Polígono no formato `"nome:x1,y1 x2,y2 x3,y3 ..."`. |
| `--heatmap` | — | Caminho para salvar a imagem do mapa de calor de tráfego. |
| `--timeline` | — | Caminho do arquivo CSV de ocupação frame a frame. |
| `--csv` | — | Caminho do arquivo CSV com todas as trajetórias e coordenadas. |
| `--vid-stride`| `1` | Salto de frames (ex: `2` processa um frame a cada dois para acelerar). |

---

## Endpoints da API REST (FastAPI)

A interface web consome a API REST assíncrona do FastAPI. A documentação interativa Swagger está disponível em `/api/docs`.

| Método | Endpoint | Finalidade |
|---|---|---|
| `GET` | `/api/config` | Retorna configurações de GPU, amostras, câmeras de teste e modelos. |
| `POST` | `/api/sources` | Registra um upload de vídeo, arquivo de amostra ou URL RTSP/câmera. |
| `GET` | `/api/sources/{id}/preview` | Retorna o quadro inicial em JPEG para desenhar a linha no editor. |
| `POST` | `/api/jobs` | Inicia o processamento assíncrono com os parâmetros definidos. |
| `GET` | `/api/jobs/{id}` | Retorna o status da tarefa, progresso atual, FPS e estatísticas parciais. |
| `GET` | `/api/jobs/{id}/frame` | Retorna o último frame anotado processado pela IA em tempo real. |
| `GET` | `/api/jobs/{id}/stream` | Stream contínuo em formato MJPEG para visualização ao vivo. |
| `POST` | `/api/jobs/{id}/cancel` | Interrompe imediatamente o processamento de uma tarefa ativa. |
| `GET` | `/api/jobs/{id}/video` | Faz o download do vídeo processado com as anotações em H.264. |
| `GET` | `/api/jobs/{id}/heatmap` | Faz o download da imagem do mapa de calor de densidade. |
| `GET` | `/api/jobs/{id}/timeline` | Exporta o arquivo CSV com a contagem de ocupação por segundo. |
| `GET` | `/api/jobs/{id}/csv` | Exporta o arquivo CSV detalhado de detecções e trajetórias. |

---

## Desempenho e Medições em Hardware Real

Testes realizados com o vídeo de demonstração `crowd_street.mp4` (445 quadros em resolução Full HD 1920×1080):

| Hardware | Modelo / Resolução | Taxa Média de Processamento | Tempo Total |
|---|---|---|---|
| **AMD Ryzen 5 5600G (6C/12T - CPU pura)** | `yolo11n` @ 640px | **~5.5 a 12.0 FPS** | ~35 segundos |
| **Intel Core i5-11400F (6 núcleos)** | `yolo11n` @ 640px | **14.9 FPS** | 29.8 segundos |
| **NVIDIA GeForce RTX 2060 SUPER (8 GB)** | `yolo11n` @ 640px | **25.9 FPS** | 17.1 segundos |
| **NVIDIA GeForce RTX 2060 SUPER (8 GB)** | `yolo11s` @ 1280px | **22.4 FPS** | 19.8 segundos |

> **Nota de Arquitetura:** Para execuções em CPU (como o Ryzen 5 5600G), o modelo `yolo11n.pt` com resolução 640px e `vid_stride=1` ou `2` oferece o equilíbrio perfeito entre velocidade e precisão. Placas de vídeo dedicadas (GPUs) brilham quando é necessário aumentar a resolução para 1280px para detectar pessoas distantes no horizonte.

---

## Estrutura do Código-Fonte

```
people-counting/
├── src/
│   ├── pipeline.py       # Núcleo da pipeline: YOLO11 + ByteTrack + Linhas + Zonas
│   ├── track.py          # Interface de linha de comando (CLI)
│   ├── webapp.py         # Servidor FastAPI: rotas, streaming, fila e codificação H.264
│   ├── counting.py       # Lógica matemática de cruzamento vetorial e tempo em zonas
│   ├── heatmap.py        # Acumulador e renderizador do mapa térmico de passadas
│   ├── drawing.py        # Renderizador OpenCV: caixas, rastros, HUD e linhas
│   └── static/
│       └── index.html    # Dashboard completo em HTML5 + CSS3 + JS moderno
├── scripts/
│   └── download_samples.py # Script utilitário para download dos vídeos de teste
├── data/                 # Diretório de vídeos de entrada (ignorado no git)
├── output/               # Diretório dos resultados gerados e relatórios (ignorado no git)
├── iniciar_dashboard.bat # Inicializador rápido com 1 clique para Windows
├── Dockerfile            # Imagem de container com suporte a CPU e GPU
├── docker-compose.yml    # Orquestração de serviços locais e web
└── requirements.txt      # Dependências do ecossistema Python
```

---

## Como Apresentar Este Projeto (Pitch Técnico)

Se você for apresentar esta Prova de Conceito (PoC) para gestores ou clientes, sugerimos a seguinte síntese:

> *"Desenvolvemos o **EdgeVision AI** para demonstrar uma arquitetura de processamento local de vídeo (Edge Computing) focada em privacidade e conformidade com a LGPD. A solução combina **YOLO11** para detecção neural e **ByteTrack** para rastreamento de trajetórias estáveis, contabilizando o fluxo de pedestres em linhas virtuais e zonas de permanência em tempo real. O processamento ocorre 100% no hardware local — sem enviar imagens para a nuvem — e disponibiliza indicadores instantâneos via dashboard web e API REST."*

---

## Licença

- Código-fonte sob licença **MIT** — consulte o arquivo [LICENSE](LICENSE).
- Vídeos de amostra cortesia do **Pexels** sob a [Licença Pexels](https://www.pexels.com/license/) (uso livre).
- Modelos e biblioteca Ultralytics distribuídos sob licença **AGPL-3.0**.
