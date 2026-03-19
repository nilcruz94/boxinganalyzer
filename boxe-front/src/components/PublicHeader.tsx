import { Link } from "react-router-dom";
import "../styles/PublicHeader.css";

export default function PublicHeader() {
  return (
    <header className="public-header">
      <Link to="/" className="public-header-brand" aria-label="Página inicial do app">
        <span className="public-header-brand-mark">BX</span>
        <span className="public-header-brand-name">Boxing Analyzer</span>
      </Link>

      <div className="public-header-actions">
        <Link to="/login" className="public-header-login">
          Entrar
        </Link>

        <Link to="/register" className="public-header-register">
          Criar conta
        </Link>
      </div>
    </header>
  );
}