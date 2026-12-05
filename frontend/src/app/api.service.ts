/** Couche HTTP du navigateur : garde les URL et formats de requête à un seul endroit. */
import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

/** En dev, /api est redirigé vers FastAPI par proxy.conf.json ; en prod, par nginx. */
const API = '/api';

/** Deux parcours disponibles dans l'interface : agent outillé ou RAG direct. */
export type Mode = 'agent' | 'ask';
/** Filtre optionnel qui limite les résultats à un type de contrat. */
export type Contract = 'habitation' | 'auto' | null;

/** Format d'un extrait renvoyé par le endpoint RAG. */
export interface Source { n: number; citation: string; text: string; score: number; }
/** Un appel d'outil visible dans la trace de l'agent. */
export interface Step { tool: string; args: Record<string, unknown>; result: unknown; }
/** Réponse HTTP de /ask. */
export interface AskResponse { answer: string; sources: Source[]; }
/** Réponse HTTP de /agent ; ses sources sont des citations textuelles. */
export interface AgentResponse { answer: string; steps: Step[]; sources: string[]; }
/** Tour conservé pour donner un peu de contexte au prochain appel agent. */
export interface Turn { role: 'user' | 'assistant'; content: string; }

@Injectable({ providedIn: 'root' })
export class ApiService {
  /** HttpClient est fourni par Angular et gère JSON, erreurs et abonnements. */
  private http = inject(HttpClient);

  ask(question: string, contract: Contract): Observable<AskResponse> {
    /** Demande une réponse en un seul passage, avec les extraits retrouvés. */
    return this.http.post<AskResponse>(`${API}/ask`, { question, contract });
  }

  agent(question: string, contract: Contract, history: Turn[]): Observable<AgentResponse> {
    /** Demande au backend de laisser l'agent choisir et enchaîner ses outils. */
    return this.http.post<AgentResponse>(`${API}/agent`, { question, contract, history });
  }
}
