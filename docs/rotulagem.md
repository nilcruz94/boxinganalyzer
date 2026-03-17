# Rotulagem de ações — Boxe AI

Este documento define o padrão de rotulagem inicial das ações do projeto.

O objetivo é manter consistência entre vídeos, anotações manuais, heurísticas e modelos treinados.

---

## Classes iniciais

As classes iniciais do projeto são:

- jab
- cross
- hook
- slip
- duck
- no_action

---

## Regras gerais de rotulagem

1. Cada ação deve ser rotulada com base no movimento predominante visível no trecho.
2. A rotulagem deve considerar o movimento completo, e não apenas um frame isolado.
3. Quando houver dúvida forte entre duas classes, priorizar `no_action`.
4. No início do projeto, o foco é detectar intenção e padrão de movimento, e não validar se o golpe acertou.
5. No começo, não diferenciar potência, precisão, dano ou contato real.
6. Se o vídeo estiver muito ruim, com oclusão forte ou sem visibilidade suficiente, preferir `no_action`.
7. Cada evento deve ter, sempre que possível:
   - frame inicial
   - frame final
   - lutador executante
   - classe da ação

---

## Unidade de rotulagem

A unidade de rotulagem é um evento temporal curto.

Cada evento representa uma ação identificável no tempo, por exemplo:

- início do jab
- extensão máxima
- retorno / finalização

Exemplo:

- frames 120 a 132 = jab do lutador A
- frames 210 a 221 = slip do lutador B

Não é necessário rotular frame por frame manualmente como classes independentes.
O ideal é rotular intervalos de frames que componham uma ação.

---

## Definições das classes

### 1. jab

Golpe reto executado com a mão da frente.

#### Características esperadas
- extensão rápida e relativamente linear do braço dianteiro
- retorno rápido à guarda
- rotação de tronco geralmente menor que no cross
- movimento curto a moderado
- pode ocorrer com pequeno avanço corporal

#### Rotular como `jab` quando
- o braço da frente sai em linha reta ou quase reta
- há clara intenção ofensiva
- o movimento é compatível com golpe direto curto da mão da frente

#### Não rotular como `jab` quando
- for apenas ajuste de guarda
- for toque sem intenção clara de golpe
- o movimento estiver ambíguo demais entre jab e outro gesto
- o golpe parecer claramente um cross

---

### 2. cross

Golpe reto executado com a mão de trás.

#### Características esperadas
- extensão do braço traseiro
- maior rotação de tronco e ombros
- geralmente mais amplitude e compromisso corporal que o jab
- pode haver transferência de peso

#### Rotular como `cross` quando
- o braço de trás executa um golpe reto
- há rotação visível do tronco / quadril
- o padrão é de golpe linear mais carregado que o jab

#### Não rotular como `cross` quando
- for apenas extensão parcial sem intenção clara
- houver dúvida muito grande entre cross e jab por conta do ângulo
- o movimento se parecer mais com hook

---

### 3. hook

Golpe curvo lateral, normalmente curto ou médio, executado em arco.

#### Características esperadas
- trajetória curva do braço
- cotovelo mais aberto lateralmente
- rotação do tronco
- movimento menos linear que jab e cross

#### Rotular como `hook` quando
- o braço descreve trajetória lateral ou semicircular
- o golpe não é predominantemente reto
- há padrão corporal compatível com golpe curvo

#### Não rotular como `hook` quando
- o movimento for reto
- o braço apenas reposicionar guarda
- a visibilidade estiver ruim demais para distinguir curvatura

---

### 4. slip

Esquiva curta lateral de cabeça e tronco, geralmente sem abaixar muito o nível.

#### Características esperadas
- deslocamento lateral da cabeça
- leve inclinação do tronco
- mudança de eixo sem grande queda vertical
- ação defensiva rápida e compacta

#### Rotular como `slip` quando
- a cabeça sair da linha de ataque de forma lateral
- houver claro movimento defensivo de evasão
- não houver queda vertical predominante

#### Não rotular como `slip` quando
- o movimento for apenas deslocamento comum de footwork
- a ação principal for abaixar o corpo
- a pessoa apenas girar levemente sem padrão defensivo claro

---

### 5. duck

Esquiva com descida do nível da cabeça e do tronco.

#### Características esperadas
- redução visível da altura da cabeça
- flexão de joelhos e/ou abaixamento do tronco
- componente vertical predominante
- ação defensiva de evasão por nível

#### Rotular como `duck` quando
- houver abaixamento claro do corpo
- o nível da cabeça cair visivelmente
- o movimento for majoritariamente para baixo, mesmo com pequeno deslocamento lateral

#### Não rotular como `duck` quando
- for apenas slip lateral
- for apenas inclinação mínima
- o atleta estiver naturalmente mais baixo por postura sem evento claro

---

### 6. no_action

Classe de segurança para frames ou trechos sem ação classificável.

#### Usar `no_action` quando
- não houver golpe identificável
- não houver esquiva identificável
- houver movimentação genérica sem padrão claro
- a qualidade do vídeo impedir decisão confiável
- houver ambiguidade relevante entre classes

#### Exemplos comuns
- guarda parada
- pequenos ajustes de postura
- caminhada / movimentação leve
- clinch confuso
- frames com oclusão forte
- gestos não classificados no escopo inicial

---

## Prioridade em caso de dúvida

Se houver conflito entre classes, usar a seguinte lógica:

1. Se não houver confiança suficiente, rotular como `no_action`
2. Entre `jab` e `cross`, observar primeiro qual braço atacou
3. Entre `slip` e `duck`, observar se o deslocamento predominante foi lateral ou para baixo
4. Entre `cross` e `hook`, observar se a trajetória foi reta ou curva

---

## O que não será rotulado nesta fase inicial

Nesta fase, não rotular separadamente:

- uppercut
- block
- parry
- clinch
- footwork
- combo
- golpe conectado
- golpe defendido
- potência do golpe
- alvo do golpe (rosto/corpo)

Esses elementos podem ser adicionados em fases futuras.

---

## Regras de qualidade para anotação

Sempre que possível:

- usar vídeos com dois lutadores visíveis
- evitar anotar trechos com oclusão extrema
- manter consistência no critério ao longo do dataset
- revisar exemplos duvidosos antes de consolidar a anotação

Se um trecho gerar dúvida recorrente, registrar o caso para revisão futura em vez de forçar uma classe incorreta.

---

## Convenção inicial de anotação

Cada anotação deve conter, idealmente:

- `video_id`
- `fighter_id`
- `start_frame`
- `end_frame`
- `action`
- `notes` (opcional)

Exemplo:

```json
{
  "video_id": "luta_001",
  "fighter_id": "A",
  "start_frame": 120,
  "end_frame": 132,
  "action": "jab",
  "notes": "movimento curto e reto da mão da frente"
}