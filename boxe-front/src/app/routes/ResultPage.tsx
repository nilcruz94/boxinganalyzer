import { Link, useLocation, useParams } from "react-router-dom";

type SummaryMetric = {
  label: string;
  value: string;
  help: string;
  tone?: "warm" | "gold" | "neutral";
};

type FighterMetric = {
  label: string;
  a: number;
  b: number;
  suffix?: string;
};

type TimelineEvent = {
  time: string;
  title: string;
  description: string;
  fighter: "A" | "B" | "N";
};

type PatternCard = {
  title: string;
  description: string;
  highlight: string;
};

const summaryMetrics: SummaryMetric[] = [
  {
    label: "Volume ofensivo",
    value: "74",
    help: "Ações relevantes organizadas na análise",
    tone: "warm",
  },
  {
    label: "Frequência de jab",
    value: "32",
    help: "Ocorrências identificadas ao longo do vídeo",
    tone: "gold",
  },
  {
    label: "Eficiência defensiva",
    value: "81%",
    help: "Resposta defensiva consolidada nos trechos ativos",
    tone: "neutral",
  },
  {
    label: "Tempo em pressão",
    value: "58%",
    help: "Trecho total com iniciativa dominante do atleta A",
    tone: "warm",
  },
  {
    label: "Ritmo médio",
    value: "6.1",
    help: "Nível de atividade por trecho analisado",
    tone: "neutral",
  },
  {
    label: "Eventos marcantes",
    value: "18",
    help: "Momentos destacados para revisão rápida",
    tone: "gold",
  },
];

const fighterMetrics: FighterMetric[] = [
  { label: "Volume ofensivo", a: 42, b: 32 },
  { label: "Jabs detectados", a: 18, b: 14 },
  { label: "Tempo em pressão", a: 58, b: 42, suffix: "%" },
  { label: "Resposta defensiva", a: 81, b: 76, suffix: "%" },
  { label: "Controle de distância", a: 61, b: 39, suffix: "%" },
];

const timelineEvents: TimelineEvent[] = [
  {
    time: "00:48",
    title: "Primeiro aumento de ritmo",
    description: "Maior troca de iniciativa e crescimento do volume ofensivo no centro da área.",
    fighter: "N",
  },
  {
    time: "02:14",
    title: "Pressão prolongada do atleta A",
    description: "Aumento de avanço frontal, menor recuo e sequência ofensiva mais contínua.",
    fighter: "A",
  },
  {
    time: "04:51",
    title: "Mudança de cadência",
    description: "Ritmo cai e a luta passa a alternar mais controle de distância.",
    fighter: "N",
  },
  {
    time: "07:08",
    title: "Resposta defensiva mais consistente do atleta B",
    description: "Trecho com mais esquivas laterais e reposicionamento após pressão.",
    fighter: "B",
  },
];

const patterns: PatternCard[] = [
  {
    title: "Padrão de esquiva",
    description:
      "A resposta defensiva do atleta B ficou mais organizada no último terço do vídeo, com melhor saída lateral.",
    highlight: "Maior consistência entre 06:40 e 07:35",
  },
  {
    title: "Controle de distância",
    description:
      "O atleta A encurtou mais o espaço nos trechos centrais, conduzindo o combate para zonas de maior pressão.",
    highlight: "Domínio espacial mais claro em 02:00–03:30",
  },
  {
    title: "Mudança de ritmo",
    description:
      "A intensidade cai no meio do vídeo e volta a crescer em momentos pontuais de troca de iniciativa.",
    highlight: "Queda visível após 04:40",
  },
  {
    title: "Sequência ofensiva",
    description:
      "A plataforma destacou blocos de produção ofensiva mais contínua do atleta A em comparação ao oponente.",
    highlight: "Pico de volume em 02:14",
  },
  {
    title: "Resposta sob pressão",
    description:
      "O atleta B teve os melhores trechos defensivos quando conseguiu sair do centro da troca e reorganizar a distância.",
    highlight: "Melhor ajuste defensivo no trecho final",
  },
  {
    title: "Momentos-chave",
    description:
      "Os eventos marcantes da luta foram organizados para revisão rápida em ordem cronológica.",
    highlight: "18 destaques disponíveis",
  },
];

const technicalInsights = [
  "O atleta A controlou melhor a iniciativa nos trechos centrais, com maior tempo em pressão e cadência ofensiva mais alta.",
  "O atleta B respondeu melhor nos minutos finais, especialmente quando conseguiu variar saída lateral e reposicionamento.",
  "A análise sugere revisar o trecho de 02:14 a 03:10 para observar pressão, volume e resposta defensiva em sequência.",
];

const eventTable = [
  {
    time: "00:48",
    type: "Mudança de ritmo",
    fighter: "Ambos",
    confidence: "Alta",
    note: "Trecho com aumento claro de atividade.",
  },
  {
    time: "02:14",
    type: "Pressão ofensiva",
    fighter: "Lutador A",
    confidence: "Alta",
    note: "Maior sequência ofensiva do vídeo.",
  },
  {
    time: "03:02",
    type: "Controle de distância",
    fighter: "Lutador A",
    confidence: "Média",
    note: "Maior imposição de faixa curta.",
  },
  {
    time: "04:51",
    type: "Queda de ritmo",
    fighter: "Ambos",
    confidence: "Alta",
    note: "Menor densidade de ações relevantes.",
  },
  {
    time: "07:08",
    type: "Resposta defensiva",
    fighter: "Lutador B",
    confidence: "Alta",
    note: "Trecho com melhor reorganização defensiva.",
  },
];

export default function ResultPage() {
  const { id } = useParams();
  const location = useLocation();

  const analysisTitle =
    (location.state as { fileName?: string } | null)?.fileName ?? "sparring_teste.mp4";

  return (
    <main className="app-page">
      <div className="app-grid-bg" />
      <div className="app-container">
        <header className="app-topbar">
          <Link to="/" className="brand">
            <span className="brand-mark">BX</span>
            <span className="brand-copy">
              <strong>Boxing Analyzer</strong>
              <small>Leitura técnica de vídeo</small>
            </span>
          </Link>

          <nav className="top-nav">
            <Link to="/" className="top-nav-link">
              Início
            </Link>
            <Link to="/upload" className="top-nav-link">
              Enviar vídeo
            </Link>
            <Link to="/history" className="top-nav-link">
              Histórico
            </Link>
          </nav>
        </header>

        <section className="page-header result-header">
          <div>
            <div className="section-kicker">Resultado da análise</div>
            <h1 className="page-title">Central de leitura tática da luta</h1>
            <p className="page-subtitle">
              Vídeo: <strong>{analysisTitle}</strong> · ID da análise: <strong>{id}</strong>
            </p>

            <div className="result-meta-row">
              <span className="meta-pill">Lutador A x Lutador B</span>
              <span className="meta-pill">08:42</span>
              <span className="meta-pill">17/03/2026</span>
              <span className="meta-pill">Análise concluída</span>
            </div>
          </div>

          <div className="header-actions">
            <Link to="/history" className="button-secondary">
              Voltar ao histórico
            </Link>
            <Link to="/upload" className="button-primary">
              Enviar novo vídeo
            </Link>
          </div>
        </section>

        <section className="summary-grid">
          {summaryMetrics.map((metric) => (
            <article key={metric.label} className={`summary-card tone-${metric.tone ?? "neutral"}`}>
              <div className="summary-label">{metric.label}</div>
              <div className="summary-value">{metric.value}</div>
              <div className="summary-help">{metric.help}</div>
            </article>
          ))}
        </section>

        <section className="result-main-grid">
          <div className="result-main-column">
            <div className="panel result-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Comparativo entre lutadores</h2>
                <span className="panel-chip">Lado a lado</span>
              </div>

              <div className="fighters-compare">
                <div className="fighter-card fighter-a">
                  <div className="fighter-card-header">
                    <span className="fighter-chip fighter-chip-a">Corner A</span>
                    <h3>Lutador A</h3>
                  </div>
                  <p>
                    Maior iniciativa nos trechos centrais, com volume ofensivo mais alto e domínio maior
                    em pressão.
                  </p>
                </div>

                <div className="fighter-card fighter-b">
                  <div className="fighter-card-header">
                    <span className="fighter-chip fighter-chip-b">Corner B</span>
                    <h3>Lutador B</h3>
                  </div>
                  <p>
                    Melhor resposta defensiva no terço final, com aumento de esquivas e reorganização
                    da distância.
                  </p>
                </div>
              </div>

              <div className="comparison-bars">
                {fighterMetrics.map((item) => {
                  const total = item.a + item.b;
                  const aWidth = total > 0 ? (item.a / total) * 100 : 50;
                  const bWidth = total > 0 ? (item.b / total) * 100 : 50;

                  return (
                    <div key={item.label} className="comparison-row">
                      <div className="comparison-row-top">
                        <span className="comparison-side side-a">
                          {item.a}
                          {item.suffix ?? ""}
                        </span>
                        <strong>{item.label}</strong>
                        <span className="comparison-side side-b">
                          {item.b}
                          {item.suffix ?? ""}
                        </span>
                      </div>

                      <div className="comparison-track dual">
                        <div className="comparison-fill fill-a" style={{ width: `${aWidth}%` }} />
                        <div className="comparison-fill fill-b" style={{ width: `${bWidth}%` }} />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>

            <div className="panel result-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Linha do tempo da análise</h2>
                <span className="panel-chip">Momentos-chave</span>
              </div>

              <div className="timeline-board">
                {timelineEvents.map((event) => (
                  <div key={`${event.time}-${event.title}`} className="timeline-event-card">
                    <div className="timeline-event-time">{event.time}</div>
                    <div className="timeline-event-content">
                      <div className="timeline-event-top">
                        <strong>{event.title}</strong>
                        <span
                          className={`event-fighter-chip ${
                            event.fighter === "A"
                              ? "fighter-chip-a"
                              : event.fighter === "B"
                                ? "fighter-chip-b"
                                : "fighter-chip-neutral"
                          }`}
                        >
                          {event.fighter === "A"
                            ? "Lutador A"
                            : event.fighter === "B"
                              ? "Lutador B"
                              : "Trecho geral"}
                        </span>
                      </div>
                      <p>{event.description}</p>
                    </div>
                  </div>
                ))}
              </div>
            </div>

            <div className="panel result-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Eventos da análise</h2>
                <span className="panel-chip">Tabela de revisão</span>
              </div>

              <div className="event-table">
                <div className="event-table-row event-table-head">
                  <span>Tempo</span>
                  <span>Evento</span>
                  <span>Lutador</span>
                  <span>Confiança</span>
                  <span>Observação</span>
                </div>

                {eventTable.map((row) => (
                  <div key={`${row.time}-${row.type}`} className="event-table-row">
                    <span>{row.time}</span>
                    <span>{row.type}</span>
                    <span>{row.fighter}</span>
                    <span>{row.confidence}</span>
                    <span>{row.note}</span>
                  </div>
                ))}
              </div>
            </div>
          </div>

          <aside className="result-side-column">
            <div className="panel result-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Padrões detectados</h2>
                <span className="panel-chip">Leitura técnica</span>
              </div>

              <div className="pattern-grid">
                {patterns.map((pattern) => (
                  <article key={pattern.title} className="pattern-card">
                    <h3>{pattern.title}</h3>
                    <p>{pattern.description}</p>
                    <div className="pattern-highlight">{pattern.highlight}</div>
                  </article>
                ))}
              </div>
            </div>

            <div className="panel result-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Leitura de movimentação</h2>
                <span className="panel-chip">Mapa simulado</span>
              </div>

              <div className="movement-map">
                <div className="movement-grid" />
                <span className="movement-point point-a" style={{ top: "18%", left: "34%" }} />
                <span className="movement-point point-a" style={{ top: "32%", left: "42%" }} />
                <span className="movement-point point-a" style={{ top: "46%", left: "48%" }} />
                <span className="movement-point point-a" style={{ top: "58%", left: "44%" }} />
                <span className="movement-point point-b" style={{ top: "22%", left: "68%" }} />
                <span className="movement-point point-b" style={{ top: "38%", left: "62%" }} />
                <span className="movement-point point-b" style={{ top: "54%", left: "58%" }} />
                <span className="movement-point point-b" style={{ top: "66%", left: "64%" }} />
              </div>

              <div className="movement-legend">
                <span className="legend-item">
                  <span className="legend-dot dot-a" />
                  Trajetória predominante do Lutador A
                </span>
                <span className="legend-item">
                  <span className="legend-dot dot-b" />
                  Trajetória predominante do Lutador B
                </span>
              </div>
            </div>

            <div className="panel result-panel highlight-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Destaques técnicos</h2>
                <span className="panel-chip">Leitura rápida</span>
              </div>

              <ul className="insight-list">
                {technicalInsights.map((insight) => (
                  <li key={insight}>{insight}</li>
                ))}
              </ul>
            </div>
          </aside>
        </section>
      </div>
    </main>
  );
}