import { useEffect, useMemo, useState } from "react";
import { Link, useLocation, useNavigate } from "react-router-dom";

type ProcessingStage = {
  id: string;
  title: string;
  description: string;
};

const stages: ProcessingStage[] = [
  {
    id: "upload",
    title: "Upload concluído",
    description: "Arquivo recebido com sucesso e validado para análise.",
  },
  {
    id: "detection",
    title: "Identificação dos atletas",
    description: "Localizando os dois lutadores no vídeo e validando a área principal de combate.",
  },
  {
    id: "tracking",
    title: "Rastreamento no vídeo",
    description: "Mantendo a leitura de posição e deslocamento ao longo dos frames.",
  },
  {
    id: "pose",
    title: "Extração de pose",
    description: "Estimando postura, pontos do corpo e base de movimentação.",
  },
  {
    id: "events",
    title: "Detecção de eventos",
    description: "Organizando momentos relevantes e padrões técnicos identificáveis.",
  },
  {
    id: "stats",
    title: "Consolidação das estatísticas",
    description: "Preparando resumo executivo, comparativos e timeline visual.",
  },
  {
    id: "report",
    title: "Preparação do relatório visual",
    description: "Montando os blocos finais da análise para revisão e histórico.",
  },
];

export default function ProcessingPage() {
  const navigate = useNavigate();
  const location = useLocation();
  const [progress, setProgress] = useState(4);

  const fileName =
    (location.state as { fileName?: string } | null)?.fileName ?? "sparring_teste.mp4";
  const fileSize =
    (location.state as { fileSize?: string } | null)?.fileSize ?? "24.60";
  const fileType =
    (location.state as { fileType?: string } | null)?.fileType ?? "video/mp4";

  useEffect(() => {
    const timer = window.setInterval(() => {
      setProgress((current) => {
        if (current >= 100) {
          window.clearInterval(timer);
          return 100;
        }
        return Math.min(current + 2, 100);
      });
    }, 130);

    return () => {
      window.clearInterval(timer);
    };
  }, []);

  const activeStageIndex = Math.min(
    stages.length - 1,
    Math.floor((progress / 100) * stages.length),
  );

  const logs = useMemo(() => {
    const baseLogs = [
      "Arquivo validado e fila técnica iniciada.",
      "Detecção preliminar dos atletas concluída.",
      "Tracking contínuo em execução.",
      "Extração de pose avançando nos trechos centrais.",
      "Eventos relevantes sendo organizados na timeline.",
      "Resumo estatístico sendo consolidado.",
      "Relatório visual preparado para revisão.",
    ];

    const visibleLogCount = Math.max(1, Math.ceil((progress / 100) * baseLogs.length));
    return baseLogs.slice(0, visibleLogCount);
  }, [progress]);

  const completed = progress >= 100;

  function goToResult() {
    navigate("/result/analise-demo-001", {
      state: {
        fileName,
        fileSize,
        fileType,
      },
    });
  }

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

        <section className="page-header">
          <div>
            <div className="section-kicker">Pipeline em execução</div>
            <h1 className="page-title">Analisando o vídeo</h1>
            <p className="page-subtitle">
              A plataforma está rastreando os atletas, organizando eventos e preparando a leitura
              técnica da luta.
            </p>
          </div>

          <div className="header-actions">
            <span className="status-pill status-processing">
              {completed ? "Análise concluída" : "Processamento em andamento"}
            </span>
          </div>
        </section>

        <section className="processing-top-summary">
          <div className="processing-meta-card">
            <strong>Arquivo</strong>
            <span>{fileName}</span>
          </div>
          <div className="processing-meta-card">
            <strong>Tamanho</strong>
            <span>{fileSize} MB</span>
          </div>
          <div className="processing-meta-card">
            <strong>Formato</strong>
            <span>{fileType}</span>
          </div>
          <div className="processing-meta-card">
            <strong>Progresso geral</strong>
            <span>{progress}%</span>
          </div>
        </section>

        <section className="processing-progress-shell">
          <div className="processing-progress-top">
            <div>
              <div className="mini-eyebrow">Etapas técnicas</div>
              <strong>{completed ? "Relatório pronto para revisão" : "Pipeline técnico em execução"}</strong>
            </div>
            <div className="processing-progress-value">{progress}%</div>
          </div>

          <div className="processing-progress-bar">
            <div className="processing-progress-fill" style={{ width: `${progress}%` }} />
          </div>
        </section>

        <section className="processing-layout">
          <div className="processing-left">
            <div className="panel stage-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Etapas da análise</h2>
                <span className="panel-chip">Pipeline técnico</span>
              </div>

              <div className="stage-list">
                {stages.map((stage, index) => {
                  const status =
                    index < activeStageIndex || completed
                      ? "completed"
                      : index === activeStageIndex
                        ? "current"
                        : "pending";

                  return (
                    <div key={stage.id} className={`stage-item stage-${status}`}>
                      <div className="stage-index">{String(index + 1).padStart(2, "0")}</div>

                      <div className="stage-content">
                        <div className="stage-top-row">
                          <h3>{stage.title}</h3>
                          <span
                            className={`stage-status stage-status-${status}`}
                          >
                            {status === "completed"
                              ? "Concluído"
                              : status === "current"
                                ? "Em andamento"
                                : "Aguardando"}
                          </span>
                        </div>
                        <p>{stage.description}</p>
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          </div>

          <aside className="processing-right">
            <div className="panel live-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Painel de acompanhamento</h2>
                <span className="panel-chip">
                  {completed ? "Fechado" : "Ao vivo"}
                </span>
              </div>

              <div className="processing-monitor">
                <div className="monitor-frame">
                  <div className="monitor-overlay">
                    <span className="frame-tag tag-a">Lutador A</span>
                    <span className="frame-tag tag-b">Lutador B</span>
                  </div>
                  <div className="monitor-grid" />
                  <div className="monitor-line horizontal" />
                  <div className="monitor-line vertical" />
                </div>

                <div className="live-stats-grid">
                  <div className="live-stat-card">
                    <span>Atletas detectados</span>
                    <strong>{progress > 20 ? "2 / 2" : "0 / 2"}</strong>
                  </div>
                  <div className="live-stat-card">
                    <span>Frames consolidados</span>
                    <strong>{Math.min(842, Math.round((842 * progress) / 100))}</strong>
                  </div>
                  <div className="live-stat-card">
                    <span>Eventos organizados</span>
                    <strong>{Math.min(18, Math.round((18 * progress) / 100))}</strong>
                  </div>
                  <div className="live-stat-card">
                    <span>Resumo estatístico</span>
                    <strong>{progress > 88 ? "Pronto" : "Em preparação"}</strong>
                  </div>
                </div>
              </div>
            </div>

            <div className="panel log-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Log da análise</h2>
                <span className="panel-chip">Simulação técnica</span>
              </div>

              <div className="log-list">
                {logs.map((log, index) => (
                  <div key={index} className="log-item">
                    <span className="log-dot" />
                    <div>
                      <strong>Etapa {index + 1}</strong>
                      <p>{log}</p>
                    </div>
                  </div>
                ))}
              </div>

              <div className="processing-actions">
                {completed ? (
                  <button type="button" className="button-primary" onClick={goToResult}>
                    Abrir resultado
                  </button>
                ) : (
                  <button type="button" className="button-secondary" disabled>
                    Aguarde a conclusão
                  </button>
                )}

                <Link to="/history" className="button-ghost">
                  Ir para histórico
                </Link>
              </div>
            </div>
          </aside>
        </section>
      </div>
    </main>
  );
}