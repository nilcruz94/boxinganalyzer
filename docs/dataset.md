# Dataset

## Estrutura dos vídeos
Os vídeos brutos devem ficar em:

- data/raw/videos/

As anotações manuais devem ficar em:

- data/raw/annotations/

## Convenção de nomes dos vídeos
Preferir nomes simples e padronizados.

Exemplos:

- luta_001.mp4
- luta_002.mp4
- sparring_001.mp4
- treino_jab_001.mp4

## Saídas intermediárias

### Tracking
Os arquivos de tracking serão salvos em:

- data/interim/tracked/

Padrão de nome:

- {nome_do_video}_tracks.csv

Exemplo:

- luta_001_tracks.csv

## Colunas padrão do CSV de tracking

- frame
- fighter_id
- track_id
- x1
- y1
- x2
- y2
- confidence
- class_id

## Saídas finais
Vídeos anotados devem ficar em:

- data/outputs/annotated_videos/

Relatórios e CSVs finais devem ficar em:

- data/outputs/reports/
- data/outputs/csv/

## Observações
No início do projeto, qualquer vídeo curto com pessoas reais já pode ser usado para validar tracking, mesmo que não seja vídeo oficial de boxe.