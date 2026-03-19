import { useMemo, useState } from "react";
import { Link } from "react-router-dom";
import PublicHeader from "../../components/PublicHeader";
import PublicFooter from "../../components/PublicFooter";
import "../../styles/HistoryPage.css";

type HistoryStatus = "Concluído" | "Em revisão" | "Processando";

type HistoryItem = {
  id: string;
  title: string;
  athletes: string;
  date: string;
  duration: string;
  status: HistoryStatus;
  type: string;
  summary: string;
  metrics: {
    volume: string;
    pressure: string;
    defense: string;
  };
};

const analyses: HistoryItem[] = [
  {
    id: "sparring-021",
    title: "Sparring técnico — sessão 21",
    athletes: "Lutador A x Lutador B",
    date: "17/03/2026",
    duration: "08:42",
    status: "Concluído",
    type: "Sparring",
    summary:
      "Maior pressão do atleta A no trecho central, com crescimento da frequência de jab e melhor ocupação do espaço.",
    metrics: {
      volume: "74 ações",
      pressure: "58% A",
      defense: "81%",
    },
  },
  {
    id: "sparring-018",
    title: "Treino de resposta defensiva",
    athletes: "Atleta principal x parceiro",
    date: "15/03/2026",
    duration: "06:18",
    status: "Concluído",
    type: "Treino técnico",
    summary:
      "Trecho final com melhor resposta defensiva, aumento de esquivas laterais e reposicionamento mais limpo.",
    metrics: {
      volume: "49 ações",
      pressure: "51% A",
      defense: "84%",
    },
  },
  {
    id: "sparring-014",
    title: "Sessão curta — pressão e distância",
    athletes: "Lutador A x Lutador B",
    date: "12/03/2026",
    duration: "05:54",
    status: "Em revisão",
    type: "Sparring",
    summary:
      "Alternância forte de iniciativa nos minutos centrais e disputa maior pelo controle de distância.",
    metrics: {
      volume: "38 ações",
      pressure: "54% A",
      defense: "76%",
    },
  },
  {
    id: "sparring-011",
    title: "Luta curta — revisão de ritmo",
    athletes: "Atleta A x Atleta B",
    date: "09/03/2026",
    duration: "04:47",
    status: "Processando",
    type: "Luta",
    summary:
      "Arquivo em processamento. O pipeline ainda está consolidando timeline e blocos de comparação.",
    metrics: {
      volume: "--",
      pressure: "--",
      defense: "--",
    },
  },
];

const filterOptions: Array<"Todos" | HistoryStatus> = [
  "Todos",
  "Concluído",
  "Em revisão",
  "Processando",
];

function getStatusClass(status: HistoryStatus) {
  switch (status) {
    case "Concluído":
      return "history-status history-status--success";
    case "Em revisão":
      return "history-status history-status--warning";
    case "Processando":
      return "history-status history-status--processing";
    default:
      return "history-status";
  }
}

export default function HistoryPage() {
  const [search, setSearch] = useState("");
  const [activeFilter, setActiveFilter] = useState<"Todos" | HistoryStatus>("Todos");

  const filteredAnalyses = useMemo(() => {
    return analyses.filter((item) => {
      const matchesFilter =
        activeFilter === "Todos" ? true : item.status === activeFilter;

      const query = search.trim().toLowerCase();
      const matchesQuery =
        query.length === 0
          ? true
          : item.title.toLowerCase().includes(query) ||
            item.athletes.toLowerCase().includes(query) ||
            item.type.toLowerCase().includes(query) ||
            item.summary.toLowerCase().includes(query);

      return matchesFilter && matchesQuery;
    });
  }, [activeFilter, search]);

  const counts = useMemo(() => {
    return {
      total: analyses.length,
      completed: analyses.filter((item) => item.status === "Concluído").length,
      review: analyses.filter((item) => item.status === "Em revisão").length,
      processing: analyses.filter((item) => item.status === "Processando").length,
    };
  }, []);

  return (
    <main className="history-page">
      <div className="history-bg" />

      <div className="history-container">
        <PublicHeader />

        <section className="history-hero">
          <div className="history-hero-copy">
            <p className="history-eyebrow">Biblioteca técnica</p>
            <h1 className="history-title">Histórico de análises</h1>
            <p className="history-description">
              Encontre lutas, sparrings e treinos já analisados, acompanhe o status de cada vídeo
              e volte rapidamente para as revisões que importam.
            </p>
          </div>

          <div className="history-hero-actions">
            <Link to="/upload" className="history-button history-button--primary">
              Novo upload
            </Link>
          </div>
        </section>

        <section className="history-stats-grid">
          <article className="history-stat-card">
            <span className="history-stat-label">Total de análises</span>
            <strong className="history-stat-value">{counts.total}</strong>
          </article>

          <article className="history-stat-card">
            <span className="history-stat-label">Concluídas</span>
            <strong className="history-stat-value">{counts.completed}</strong>
          </article>

          <article className="history-stat-card">
            <span className="history-stat-label">Em revisão</span>
            <strong className="history-stat-value">{counts.review}</strong>
          </article>

          <article className="history-stat-card">
            <span className="history-stat-label">Processando</span>
            <strong className="history-stat-value">{counts.processing}</strong>
          </article>
        </section>

        <section className="history-toolbar">
          <div className="history-search-block">
            <label htmlFor="history-search" className="history-toolbar-label">
              Buscar análise
            </label>
            <input
              id="history-search"
              type="text"
              value={search}
              onChange={(event) => setSearch(event.target.value)}
              placeholder="Buscar por título, atleta, tipo ou resumo"
              className="history-search-input"
            />
          </div>

          <div className="history-filter-block">
            <span className="history-toolbar-label">Filtrar por status</span>

            <div className="history-filter-row">
              {filterOptions.map((option) => (
                <button
                  key={option}
                  type="button"
                  className={`history-filter-chip ${
                    activeFilter === option ? "history-filter-chip--active" : ""
                  }`}
                  onClick={() => setActiveFilter(option)}
                >
                  {option}
                </button>
              ))}
            </div>
          </div>
        </section>

        <section className="history-list">
          {filteredAnalyses.map((item) => (
            <article key={item.id} className="history-card">
              <div className="history-card-top">
                <div className="history-card-copy">
                  <div className="history-card-meta">
                    {item.type} · {item.date} · {item.duration}
                  </div>

                  <h2 className="history-card-title">{item.title}</h2>
                  <p className="history-card-athletes">{item.athletes}</p>
                </div>

                <span className={getStatusClass(item.status)}>{item.status}</span>
              </div>

              <p className="history-card-summary">{item.summary}</p>

              <div className="history-card-metrics">
                <div className="history-metric">
                  <span className="history-metric-label">Volume ofensivo</span>
                  <strong className="history-metric-value">{item.metrics.volume}</strong>
                </div>

                <div className="history-metric">
                  <span className="history-metric-label">Tempo em pressão</span>
                  <strong className="history-metric-value">{item.metrics.pressure}</strong>
                </div>

                <div className="history-metric">
                  <span className="history-metric-label">Resposta defensiva</span>
                  <strong className="history-metric-value">{item.metrics.defense}</strong>
                </div>
              </div>

              <div className="history-card-actions">
                <Link
                  to={`/result/${item.id}`}
                  className="history-button history-button--primary history-button--sm"
                >
                  Abrir análise
                </Link>

                <button
                  type="button"
                  className="history-button history-button--secondary history-button--sm"
                >
                  Ver resumo
                </button>

                <button
                  type="button"
                  className="history-button history-button--ghost history-button--sm"
                >
                  Comparar
                </button>
              </div>
            </article>
          ))}

          {filteredAnalyses.length === 0 && (
            <div className="history-empty-state">
              <div className="history-empty-title">Nenhuma análise encontrada</div>
              <p className="history-empty-text">
                Ajuste os filtros ou envie um novo vídeo para começar a montar sua biblioteca
                técnica.
              </p>

              <Link
                to="/upload"
                className="history-button history-button--primary history-button--sm"
              >
                Enviar vídeo
              </Link>
            </div>
          )}
        </section>

        <PublicFooter />
      </div>
    </main>
  );
}