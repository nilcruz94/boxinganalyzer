import { ChangeEvent, useEffect, useMemo, useState } from "react";
import { Link, useNavigate } from "react-router-dom";

const extractionItems = [
  {
    title: "Rastreamento dos lutadores",
    description: "Identificação dos dois atletas ao longo do vídeo para leitura comparativa.",
  },
  {
    title: "Leitura de guarda e deslocamento",
    description: "Base de pose e movimentação para revisão técnica do combate.",
  },
  {
    title: "Eventos relevantes",
    description: "Organização dos momentos-chave para timeline e revisão rápida.",
  },
  {
    title: "Estatísticas úteis para treino",
    description: "Resumo com indicadores que ajudam na análise do sparring.",
  },
];

const recommendations = [
  "Dois atletas visíveis durante a maior parte do vídeo",
  "Câmera relativamente estável",
  "Boa iluminação e pouco corte",
  "Vídeos curtos ajudam no primeiro teste",
];

export default function UploadPage() {
  const navigate = useNavigate();
  const [selectedFile, setSelectedFile] = useState<File | null>(null);
  const [previewUrl, setPreviewUrl] = useState<string>("");

  useEffect(() => {
    if (!selectedFile) {
      setPreviewUrl("");
      return;
    }

    const url = URL.createObjectURL(selectedFile);
    setPreviewUrl(url);

    return () => {
      URL.revokeObjectURL(url);
    };
  }, [selectedFile]);

  const fileInfo = useMemo(() => {
    if (!selectedFile) return null;

    const sizeMb = (selectedFile.size / (1024 * 1024)).toFixed(2);

    return {
      name: selectedFile.name,
      type: selectedFile.type || "video/*",
      sizeMb,
      estimatedDuration: "Até 12 min",
    };
  }, [selectedFile]);

  function handleChange(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0] ?? null;
    setSelectedFile(file);
  }

  function handleStartProcessing() {
    navigate("/processing", {
      state: {
        fileName: selectedFile?.name ?? "sparring_teste.mp4",
        fileSize: fileInfo?.sizeMb ?? "24.60",
        fileType: fileInfo?.type ?? "video/mp4",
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
            <Link to="/upload" className="top-nav-link is-active">
              Enviar vídeo
            </Link>
            <Link to="/history" className="top-nav-link">
              Histórico
            </Link>
          </nav>
        </header>

        <section className="page-header">
          <div>
            <div className="section-kicker">Novo vídeo</div>
            <h1 className="page-title">Enviar vídeo para análise</h1>
            <p className="page-subtitle">
              Carregue uma luta, sparring ou treino técnico para iniciar a leitura dos atletas,
              da movimentação e dos momentos relevantes do combate.
            </p>
          </div>

          <div className="header-actions">
            <Link to="/" className="button-ghost">
              Voltar ao início
            </Link>
            <Link to="/history" className="button-secondary">
              Ver histórico
            </Link>
          </div>
        </section>

        <section className="upload-layout">
          <div className="upload-main">
            <div className="panel upload-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Arquivo do vídeo</h2>
                <span className="panel-chip">MP4 · MOV · WebM</span>
              </div>

              <label htmlFor="video-file" className="upload-dropzone">
                <div className="upload-icon-ring">
                  <span className="upload-icon-core">▶</span>
                </div>
                <h3>Arraste o vídeo aqui ou clique para selecionar</h3>
                <p>
                  A análise foi pensada para receber sparrings, lutas e treinos técnicos com dois
                  atletas visíveis.
                </p>
                <span className="button-primary compact">Selecionar arquivo</span>
              </label>

              <input
                id="video-file"
                type="file"
                accept="video/*"
                className="visually-hidden"
                onChange={handleChange}
              />

              <div className="upload-guidelines">
                <div className="upload-guideline-card">
                  <strong>Formatos aceitos</strong>
                  <span>MP4, MOV e WebM</span>
                </div>
                <div className="upload-guideline-card">
                  <strong>Duração recomendada</strong>
                  <span>Até 20 minutos por vídeo</span>
                </div>
                <div className="upload-guideline-card">
                  <strong>Tamanho sugerido</strong>
                  <span>Até 1 GB no fluxo inicial</span>
                </div>
              </div>
            </div>

            <div className="panel upload-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Prévia e resumo</h2>
                <span className="panel-chip">Leitura inicial</span>
              </div>

              {selectedFile && previewUrl ? (
                <div className="video-preview-shell">
                  <video controls className="video-preview">
                    <source src={previewUrl} type={selectedFile.type} />
                    Seu navegador não suporta prévia de vídeo.
                  </video>

                  <div className="file-summary-card">
                    <div className="file-summary-main">
                      <div className="file-summary-name">{fileInfo?.name}</div>
                      <div className="file-summary-meta">
                        {fileInfo?.type} · {fileInfo?.sizeMb} MB · {fileInfo?.estimatedDuration}
                      </div>
                    </div>

                    <div className="file-summary-actions">
                      <button
                        type="button"
                        className="button-primary"
                        onClick={handleStartProcessing}
                      >
                        Iniciar análise
                      </button>
                      <button
                        type="button"
                        className="button-secondary"
                        onClick={() => setSelectedFile(null)}
                      >
                        Trocar arquivo
                      </button>
                    </div>
                  </div>
                </div>
              ) : (
                <div className="empty-state-panel">
                  <div className="empty-state-title">Nenhum vídeo selecionado ainda</div>
                  <p>
                    Quando o arquivo for carregado, esta área exibirá a prévia do vídeo e o resumo
                    do material enviado.
                  </p>
                </div>
              )}
            </div>
          </div>

          <aside className="upload-sidebar">
            <div className="panel side-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">O que será extraído deste vídeo</h2>
                <span className="panel-chip">Leitura técnica</span>
              </div>

              <div className="stack-list">
                {extractionItems.map((item) => (
                  <div key={item.title} className="stack-list-item">
                    <h3>{item.title}</h3>
                    <p>{item.description}</p>
                  </div>
                ))}
              </div>
            </div>

            <div className="panel side-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">Recomendações para melhor análise</h2>
                <span className="panel-chip">Qualidade de entrada</span>
              </div>

              <ul className="check-list">
                {recommendations.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>

            <div className="panel side-panel highlight-panel">
              <div className="panel-title-row">
                <h2 className="panel-title">O que você verá no resultado</h2>
                <span className="panel-chip">Saída visual</span>
              </div>

              <ul className="check-list">
                <li>Resumo executivo da análise</li>
                <li>Comparação entre lutadores</li>
                <li>Linha do tempo do sparring</li>
                <li>Eventos relevantes para revisão</li>
                <li>Histórico técnico organizado</li>
              </ul>
            </div>
          </aside>
        </section>
      </div>
    </main>
  );
}