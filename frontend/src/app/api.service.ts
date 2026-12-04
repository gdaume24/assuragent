import { HttpClient } from '@angular/common/http';
import { Injectable, inject } from '@angular/core';
import { Observable } from 'rxjs';

/** En dev, /api est redirigé vers FastAPI par proxy.conf.json ; en prod, par nginx. */
const API = '/api';

export type Mode = 'agent' | 'ask';
export type Contract = 'habitation' | 'auto' | null;

export interface Source { n: number; citation: string; text: string; score: number; }
export interface Step { tool: string; args: Record<string, unknown>; result: unknown; }
export interface AskResponse { answer: string; sources: Source[]; }
export interface AgentResponse { answer: string; steps: Step[]; sources: string[]; }
export interface Turn { role: 'user' | 'assistant'; content: string; }

@Injectable({ providedIn: 'root' })
export class ApiService {
  private http = inject(HttpClient);

  ask(question: string, contract: Contract): Observable<AskResponse> {
    return this.http.post<AskResponse>(`${API}/ask`, { question, contract });
  }

  agent(question: string, contract: Contract, history: Turn[]): Observable<AgentResponse> {
    return this.http.post<AgentResponse>(`${API}/agent`, { question, contract, history });
  }
}
