import { Link } from "react-router-dom";
import PublicHeader from "../../components/PublicHeader";
import PublicFooter from "../../components/PublicFooter";

type Benefit = {
  title: string;
  description: string;
};

type Audience = {
  title: string;
  description: string;
};

const benefits: Benefit[] = [
  {
    title: "Revise com mais clareza",
    description:
      "Volte aos momentos importantes do vídeo sem depender só da memória do treino ou do sparring.",
  },
  {
    title: "Organize suas sessões",
    description:
      "Mantenha lutas, sparrings e treinos reunidos em um só lugar para revisão contínua.",
  },
  {
    title: "Acompanhe sua evolução",
    description:
      "Crie um histórico técnico para comparar sessões e entender melhor sua progressão.",
  },
];

const audiences: Audience[] = [
  {
    title: "Atletas",
    description:
      "Para quem quer enxergar melhor a própria performance e evoluir com base em vídeo.",
  },
  {
    title: "Treinadores",
    description:
      "Para revisar sessões com mais objetividade e transformar vídeo em orientação prática.",
  },
  {
    title: "Equipes",
    description:
      "Para organizar análises, manter histórico e construir uma base técnica consultável.",
  },
];

export default function HomePage() {
  return (
    <main className="home-page">
      <div className="home-bg" />

      <div className="home-container">
        <PublicHeader />

        <section className="hero-section">
          <div className="hero-copy">
            <p className="hero-eyebrow">Vídeo, revisão e evolução no boxe</p>

            <h1 className="hero-title">
              Analise suas lutas e sparrings de forma mais organizada
            </h1>

            <p className="hero-description">
              Reúna seus vídeos, revise sessões com mais clareza e construa um histórico técnico
              para acompanhar sua evolução no boxe.
            </p>

            <div className="hero-actions">
              <Link to="/register" className="home-primary-button">
                Começar agora
              </Link>
              <Link to="/login" className="home-secondary-button">
                Já tenho conta
              </Link>
            </div>
          </div>
        </section>

        <section className="info-section">
          <div className="section-heading">
            <h2>Por que usar o Boxing Analyzer</h2>
            <p>
              A plataforma foi pensada para transformar vídeo em revisão útil, com mais contexto,
              mais organização e menos perda de tempo.
            </p>
          </div>

          <div className="benefits-grid">
            {benefits.map((item) => (
              <article key={item.title} className="info-card">
                <h3>{item.title}</h3>
                <p>{item.description}</p>
              </article>
            ))}
          </div>
        </section>

        <section className="info-section">
          <div className="section-heading">
            <h2>Feito para quem usa vídeo como ferramenta de evolução</h2>
            <p>
              Seja para rever a própria performance, orientar atletas ou organizar sessões, o app foi
              desenhado para o contexto real do boxe.
            </p>
          </div>

          <div className="audience-grid">
            {audiences.map((item) => (
              <article key={item.title} className="info-card info-card--compact">
                <h3>{item.title}</h3>
                <p>{item.description}</p>
              </article>
            ))}
          </div>
        </section>

        <PublicFooter />
      </div>
    </main>
  );
}